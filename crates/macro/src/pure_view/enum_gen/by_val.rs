//! By-value enum variant protocol generator: emits `HasVariants`, `VariantCheck`, `VariantExtract`
//! (skipping `opaque` variants), `VariantInject`, and the `__FyAssertNoCustomDrop` guard that
//! statically rejects custom `impl Drop`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::Ident;

use super::EnumGenContext;
use super::parse::{ParsedVariant, VariantKind, raw_payload_type, variant_wildcard_pattern};

/// Generates by-value `HasVariants`, `VariantCheck`, `VariantExtract`, `VariantInject`, and the
/// custom-`Drop` guard.
pub(super) fn gen_by_val_impls(
    ctx: &EnumGenContext<'_>,
    variants_list_ty: &TokenStream,
) -> TokenStream {
    let (impl_generics, ty_generics, orig_where) = ctx.split_generics();
    let core_path = ctx.core_path;
    let enum_ident = ctx.enum_ident;
    let mod_ident = &ctx.mod_ident;

    let trait_path = quote!(#core_path::pure::variant::HasVariants);
    let verify_body = super::gen_variants_verify_body(ctx, &trait_path);
    let has_variants_impl = quote! {
        // SAFETY: Covers every reachable variant of `#enum_ident` in strict slot order.
        #[allow(deprecated)]
        unsafe impl #impl_generics #trait_path
            for #enum_ident #ty_generics #orig_where
        {
            type Enum = #mod_ident::Enum;
            type Variants = #variants_list_ty;

            #[doc(hidden)]
            fn __fy_macro_verify() {
                #verify_body
            }
        }
    };

    let fallback_arm = if ctx.variant_count() > 1 {
        quote!(other => ::core::result::Result::Err(other),)
    } else {
        TokenStream::new()
    };

    let per_variant: Vec<TokenStream> = ctx
        .variants
        .iter()
        .map(|pv| gen_single_variant_by_val(ctx, pv, &fallback_arm))
        .collect();
    let guard_impl_generics = ctx.view_impl_generics();
    let guard_where = &ctx.view_where;

    quote! {
        #has_variants_impl
        #(#per_variant)*

        // Statically reject enums with a custom `impl Drop` (including all-`Copy` / unit variants,
        // preventing side-effecting `Drop` during `VariantExtract`).
        const _: () = {
            #[allow(dead_code)]
            trait __FyAssertNoCustomDrop {}
            #[allow(drop_bounds)]
            impl<__FyT: ?::core::marker::Sized + ::core::ops::Drop> __FyAssertNoCustomDrop for __FyT {}
            #[allow(deprecated)]
            impl #guard_impl_generics __FyAssertNoCustomDrop for #enum_ident #ty_generics #guard_where {}
        };
    }
}

fn gen_single_variant_by_val(
    ctx: &EnumGenContext<'_>,
    pv: &ParsedVariant<'_>,
    fallback_arm: &TokenStream,
) -> TokenStream {
    let (impl_generics, ty_generics, orig_where) = ctx.split_generics();
    let core_path = ctx.core_path;
    let enum_ident = ctx.enum_ident;
    let mod_ident = &ctx.mod_ident;
    let v_ident = pv.ident;
    let check_pat = variant_wildcard_pattern(enum_ident, pv);
    let raw_payload = raw_payload_type(pv, mod_ident);
    let (extract_arm, inject_body) = build_extract_and_inject_bodies(pv, mod_ident);

    let extract_impl = if pv.has_any_opaque_field() {
        TokenStream::new()
    } else {
        quote! {
            // SAFETY: Moves out the payload losslessly when matching variant `#v_ident` (which has
            // no `opaque` fields) and returns `Err(self)` otherwise; combined with
            // `__FyAssertNoCustomDrop` below, this guarantees zero drop side effects and preserves
            // strong `PureEq` equivalence.
            #[allow(deprecated, unreachable_code)]
            unsafe impl #impl_generics #core_path::pure::variant::VariantExtract<#mod_ident::#v_ident>
                for #enum_ident #ty_generics #orig_where
            {
                type Payload = #raw_payload;

                #[inline]
                fn extract(self) -> ::core::result::Result<Self::Payload, Self> {
                    match self {
                        #extract_arm
                        #fallback_arm
                    }
                }
            }
        }
    };

    quote! {
        // SAFETY: Checks only the enum discriminant without touching any payload; always
        // terminates without side effects.
        #[allow(deprecated, unreachable_code)]
        unsafe impl #impl_generics #core_path::pure::variant::VariantCheck<#mod_ident::#v_ident>
            for #enum_ident #ty_generics #orig_where
        {
            #[inline]
            fn is_variant(&self) -> ::core::primitive::bool {
                ::core::matches!(self, #check_pat)
            }
        }

        #extract_impl

        // SAFETY: Constructs variant `#v_ident` with no side effects and no drops.
        #[allow(deprecated, unreachable_code)]
        unsafe impl #impl_generics #core_path::pure::variant::VariantInject<#mod_ident::#v_ident>
            for #enum_ident #ty_generics #orig_where
        {
            type Payload = #raw_payload;

            #[inline]
            fn inject(payload: Self::Payload) -> Self {
                #inject_body
            }
        }
    }
}

fn build_extract_and_inject_bodies(
    pv: &ParsedVariant<'_>,
    mod_ident: &Ident,
) -> (TokenStream, TokenStream) {
    let v_ident = pv.ident;
    match &pv.kind {
        VariantKind::Unit {
            brace_syntax,
            paren_syntax,
        } => {
            let ctor = if *brace_syntax {
                quote!(Self::#v_ident {})
            } else if *paren_syntax {
                quote!(Self::#v_ident())
            } else {
                quote!(Self::#v_ident)
            };
            (
                quote!(#ctor => ::core::result::Result::Ok(()),),
                quote! {
                    let () = payload;
                    #ctor
                },
            )
        }
        VariantKind::SingleTuple { .. } => (
            quote!(Self::#v_ident(__fy_0) => ::core::result::Result::Ok(__fy_0),),
            quote!(Self::#v_ident(payload)),
        ),
        VariantKind::MultiTuple { tys } => {
            let binds: Vec<Ident> = (0..tys.len()).map(|i| format_ident!("__fy_{i}")).collect();
            (
                quote!(Self::#v_ident(#(#binds),*) => ::core::result::Result::Ok((#(#binds),*)),),
                quote! {
                    let (#(#binds),*) = payload;
                    Self::#v_ident(#(#binds),*)
                },
            )
        }
        VariantKind::Named {
            all_fields,
            fields_ty_ident,
            ..
        } => {
            let mut pat_binds = Vec::with_capacity(all_fields.len());
            let mut field_inits = Vec::with_capacity(all_fields.len());
            for (i, (f, _, _)) in all_fields.iter().enumerate() {
                let bind = format_ident!("__fy_{i}");
                pat_binds.push(quote!(#f: #bind));
                field_inits.push(quote!(#f: #bind));
            }
            (
                quote! {
                    Self::#v_ident { #(#pat_binds),* } => ::core::result::Result::Ok(
                        #mod_ident::#fields_ty_ident { #(#field_inits),* }
                    ),
                },
                quote! {
                    let #mod_ident::#fields_ty_ident { #(#pat_binds),* } = payload;
                    Self::#v_ident { #(#field_inits),* }
                },
            )
        }
    }
}
