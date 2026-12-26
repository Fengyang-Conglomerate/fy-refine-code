//! Shared-reference `BaseVariantExtract<mod::V, &'a View>` generator for enums.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Ident, Type};

use crate::util::{merge_where_clause, type_mentions_type_or_const_param};

use super::EnumGenContext;
use super::parse::{ParsedVariant, VariantKind, variant_wildcard_pattern};

/// Generates `BaseVariantExtract` for a single non-`opaque` variant.
pub(super) fn gen_base_variant_extract(
    ctx: &EnumGenContext<'_>,
    pv: &ParsedVariant<'_>,
) -> TokenStream {
    let fallback_arm = if ctx.variant_count() > 1 {
        quote!(_ => ::core::option::Option::None,)
    } else {
        TokenStream::new()
    };

    match &pv.kind {
        VariantKind::Unit { .. } => gen_unit_extract(ctx, pv),
        VariantKind::SingleTuple { ty } => gen_single_tuple_extract(ctx, pv, ty, &fallback_arm),
        VariantKind::MultiTuple { tys } => gen_multi_tuple_extract(ctx, pv, tys, &fallback_arm),
        VariantKind::Named {
            all_fields,
            payload_view_ident,
            ..
        } => gen_named_extract(ctx, pv, all_fields, payload_view_ident, &fallback_arm),
    }
}

fn gen_unit_extract(ctx: &EnumGenContext<'_>, pv: &ParsedVariant<'_>) -> TokenStream {
    let (_, ty_generics, _) = ctx.split_generics();
    let view_where = &ctx.view_where;
    let impl_params_lt = &ctx.impl_params_lt;
    let lt = &ctx.lt;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let mod_ident = &ctx.mod_ident;
    let v_ident = pv.ident;
    let pat = variant_wildcard_pattern(ctx.enum_ident, pv);

    quote! {
        // SAFETY: Checks only the immutable discriminant without touching any other variant's
        // payload; always terminates without side effects.
        #[allow(deprecated)]
        unsafe impl #impl_params_lt
            #core_path::pure::variant::BaseVariantExtract<
                #mod_ident::#v_ident,
                &#lt #view_ident #ty_generics,
            > for #view_ident #ty_generics
        #view_where
        {
            type Payload = ();

            #[inline]
            fn extract_base(input: &#lt #view_ident #ty_generics) -> ::core::option::Option<()> {
                ::core::matches!(&input.0, #pat).then_some(())
            }
        }
    }
}

fn gen_single_tuple_extract(
    ctx: &EnumGenContext<'_>,
    pv: &ParsedVariant<'_>,
    ty: &Type,
    fallback_arm: &TokenStream,
) -> TokenStream {
    let (_, ty_generics, _) = ctx.split_generics();
    let impl_params_lt = &ctx.impl_params_lt;
    let lt = &ctx.lt;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let mod_ident = &ctx.mod_ident;
    let enum_ident = ctx.enum_ident;
    let v_ident = pv.ident;

    let mut extra = Vec::new();
    if type_mentions_type_or_const_param(ty, &ctx.generic_params) {
        extra.push(syn::parse_quote!(#ty: #core_path::pure::view::HasView));
    }
    let merged_where = merge_where_clause(ctx.view_where.as_ref(), extra);

    quote! {
        // SAFETY: Extracts variant `#v_ident`'s payload and reduces it to its canonical pure
        // observation view, respecting the view firewall and matching the discriminant.
        #[allow(deprecated, unreachable_code)]
        unsafe impl #impl_params_lt
            #core_path::pure::variant::BaseVariantExtract<
                #mod_ident::#v_ident,
                &#lt #view_ident #ty_generics,
            > for #view_ident #ty_generics
        #merged_where
        {
            type Payload = &#lt <#ty as #core_path::pure::view::HasView>::View;

            #[inline]
            fn extract_base(
                input: &#lt #view_ident #ty_generics,
            ) -> ::core::option::Option<Self::Payload> {
                match &input.0 {
                    #enum_ident::#v_ident(__fy_0) => {
                        ::core::option::Option::Some(
                            <Self as #core_path::pure::variant::BaseVariantExtract<
                                #mod_ident::#v_ident,
                                &#lt #view_ident #ty_generics,
                            >>::__fy_macro_view(__fy_0)
                        )
                    }
                    #fallback_arm
                }
            }
        }
    }
}

fn gen_multi_tuple_extract(
    ctx: &EnumGenContext<'_>,
    pv: &ParsedVariant<'_>,
    tys: &[Type],
    fallback_arm: &TokenStream,
) -> TokenStream {
    let (_, ty_generics, _) = ctx.split_generics();
    let impl_params_lt = &ctx.impl_params_lt;
    let lt = &ctx.lt;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let mod_ident = &ctx.mod_ident;
    let enum_ident = ctx.enum_ident;
    let v_ident = pv.ident;

    let mut extra = Vec::new();
    for ty in tys {
        if type_mentions_type_or_const_param(ty, &ctx.generic_params) {
            extra.push(syn::parse_quote!(#ty: #core_path::pure::view::HasView));
        }
    }
    let merged_where = merge_where_clause(ctx.view_where.as_ref(), extra);
    let binds: Vec<Ident> = (0..tys.len()).map(|i| format_ident!("__fy_{i}")).collect();
    let payload_tys: Vec<TokenStream> = tys
        .iter()
        .map(|ty| quote!(&#lt <#ty as #core_path::pure::view::HasView>::View))
        .collect();
    let view_exprs: Vec<TokenStream> = binds
        .iter()
        .map(|b| {
            quote! {
                <Self as #core_path::pure::variant::BaseVariantExtract<
                    #mod_ident::#v_ident,
                    &#lt #view_ident #ty_generics,
                >>::__fy_macro_view(#b)
            }
        })
        .collect();

    quote! {
        // SAFETY: Reduces each field of multi-field tuple variant `#v_ident` to a tuple of
        // canonical read-only views, respecting the view firewall.
        #[allow(deprecated, unreachable_code)]
        unsafe impl #impl_params_lt
            #core_path::pure::variant::BaseVariantExtract<
                #mod_ident::#v_ident,
                &#lt #view_ident #ty_generics,
            > for #view_ident #ty_generics
        #merged_where
        {
            type Payload = (#(#payload_tys),*);

            #[inline]
            fn extract_base(
                input: &#lt #view_ident #ty_generics,
            ) -> ::core::option::Option<Self::Payload> {
                match &input.0 {
                    #enum_ident::#v_ident(#(#binds),*) => {
                        ::core::option::Option::Some((#(#view_exprs),*))
                    }
                    #fallback_arm
                }
            }
        }
    }
}

fn gen_named_extract(
    ctx: &EnumGenContext<'_>,
    pv: &ParsedVariant<'_>,
    all_fields: &[(&Ident, Type, bool)],
    payload_view_ident: &Ident,
    fallback_arm: &TokenStream,
) -> TokenStream {
    let visible: Vec<(&Ident, &Type)> = all_fields
        .iter()
        .filter(|(_, _, is_opaque)| !*is_opaque)
        .map(|(f_ident, ty, _)| (*f_ident, ty))
        .collect();
    if visible.is_empty() {
        return gen_unit_extract(ctx, pv);
    }

    let (_, ty_generics, _) = ctx.split_generics();
    let impl_params_lt = &ctx.impl_params_lt;
    let lt = &ctx.lt;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let mod_ident = &ctx.mod_ident;
    let enum_ident = ctx.enum_ident;
    let v_ident = pv.ident;

    let mut extra = Vec::new();
    for (_, ty) in &visible {
        if type_mentions_type_or_const_param(ty, &ctx.generic_params) {
            extra.push(syn::parse_quote!(#ty: #core_path::pure::view::HasView));
        }
    }
    let merged_where = merge_where_clause(ctx.view_where.as_ref(), extra);
    let payload_args: Vec<TokenStream> = visible
        .iter()
        .map(|(_, ty)| quote!(<#ty as #core_path::pure::view::HasView>::View))
        .collect();
    let rest_dots = if visible.len() < all_fields.len() {
        quote!(, ..)
    } else {
        TokenStream::new()
    };
    let mut pat_fields = Vec::with_capacity(visible.len());
    let mut view_args = Vec::with_capacity(visible.len());
    for (i, (f, _)) in visible.iter().enumerate() {
        let bind = format_ident!("__fy_{i}");
        pat_fields.push(quote!(#f: #bind));
        view_args.push(quote! {
            <Self as #core_path::pure::variant::BaseVariantExtract<
                #mod_ident::#v_ident,
                &#lt #view_ident #ty_generics,
            >>::__fy_macro_view(#bind)
        });
    }

    quote! {
        // SAFETY: Extracts only non-`opaque` fields and reduces them into the canonical pure
        // observation view wrapper `#payload_view_ident`.
        #[allow(deprecated, unreachable_code)]
        unsafe impl #impl_params_lt
            #core_path::pure::variant::BaseVariantExtract<
                #mod_ident::#v_ident,
                &#lt #view_ident #ty_generics,
            > for #view_ident #ty_generics
        #merged_where
        {
            type Payload = #mod_ident::#payload_view_ident<#lt, #(#payload_args),*>;

            #[inline]
            fn extract_base(
                input: &#lt #view_ident #ty_generics,
            ) -> ::core::option::Option<Self::Payload> {
                match &input.0 {
                    #enum_ident::#v_ident { #(#pat_fields),* #rest_dots } => {
                        ::core::option::Option::Some(
                            #mod_ident::#payload_view_ident::__fy_new(#(#view_args),*)
                        )
                    }
                    #fallback_arm
                }
            }
        }
    }
}
