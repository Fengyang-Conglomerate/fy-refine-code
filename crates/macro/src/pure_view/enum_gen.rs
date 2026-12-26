//! Main entry point for enum `#[derive(PureView)]` code generation:
//! - [`parse`]: parses variant shapes, checks naming and `opaque` validity, and constructs payload
//!   types and wildcard patterns;
//! - [`named_payload`]: generates `<Variant>Fields` (with `PureDrop`/`PureClone`), `<Variant>View`,
//!   and the second-level projection operator module for named-field variants;
//! - [`extract`]: generates shared-reference `BaseVariantExtract` impls;
//! - [`by_val`]: generates by-value `HasVariants`/`VariantCheck`/`VariantExtract`/`VariantInject`
//!   impls and the custom-`Drop` guard.

use std::collections::HashSet;

use proc_macro2::TokenStream;
use quote::quote;
use syn::{DataEnum, DeriveInput, Error, Generics, Ident, Path, Result, Visibility, WhereClause};

use crate::attr::ContainerAttrs;
use crate::util::{
    GenericParamNames, child_module_vis, generics_for_view, grandchild_module_vis,
    impl_params_with_extra_types, impl_params_with_lifetime, merge_where_clause, peano_index,
    resolve_module_ident, self_type_from_input, strip_raw_ident,
};

mod by_val;
mod extract;
mod named_payload;
mod parse;

use parse::{
    ParsedVariant, VariantKind, parse_variants, raw_payload_type, variant_wildcard_pattern,
};

/// Shared context for enum code generation, avoiding long parameter lists across submodules.
struct EnumGenContext<'a> {
    input: &'a DeriveInput,
    enum_ident: &'a Ident,
    view_ident: &'a Ident,
    mod_ident: Ident,
    vis: &'a Visibility,
    child_vis: Visibility,
    grandchild_vis: Visibility,
    core_path: &'a Path,
    no_by_val: bool,
    view_generics: Generics,
    view_where: Option<WhereClause>,
    generic_params: GenericParamNames,
    lt: syn::Lifetime,
    impl_params_lt: TokenStream,
    variants: Vec<ParsedVariant<'a>>,
}

impl<'a> EnumGenContext<'a> {
    fn new(
        input: &'a DeriveInput,
        data_enum: &'a DataEnum,
        attrs: &ContainerAttrs,
        core_path: &'a Path,
        view_ident: &'a Ident,
    ) -> Result<Self> {
        let self_ty = self_type_from_input(input);
        let (_, _, orig_where) = input.generics.split_for_impl();
        let view_generics = generics_for_view(&input.generics, &self_ty);
        let view_where = view_generics.where_clause.clone();
        let variants = parse_variants(data_enum, &self_ty, orig_where)?;
        let mod_ident =
            resolve_module_ident(&input.ident, view_ident, attrs.module_ident.as_ref())?;
        let generic_params = GenericParamNames::from_generics(&input.generics);
        let lt = generic_params.fresh_lifetime("__fy_a");
        let impl_params_lt = impl_params_with_lifetime(&view_generics, &lt);

        Ok(Self {
            input,
            enum_ident: &input.ident,
            view_ident,
            mod_ident,
            vis: &input.vis,
            child_vis: child_module_vis(&input.vis),
            grandchild_vis: grandchild_module_vis(&input.vis),
            core_path,
            no_by_val: attrs.no_by_val,
            view_generics,
            view_where,
            generic_params,
            lt,
            impl_params_lt,
            variants,
        })
    }

    pub(super) fn split_generics(
        &self,
    ) -> (
        syn::ImplGenerics<'a>,
        syn::TypeGenerics<'a>,
        Option<&'a WhereClause>,
    ) {
        self.input.generics.split_for_impl()
    }

    pub(super) fn view_impl_generics(&self) -> syn::ImplGenerics<'_> {
        self.view_generics.split_for_impl().0
    }

    pub(super) fn variant_count(&self) -> usize {
        self.variants.len()
    }
}

/// Expands the complete variant protocol for an enum.
pub(crate) fn expand(
    input: &DeriveInput,
    data_enum: &DataEnum,
    attrs: &ContainerAttrs,
    core_path: &Path,
    view_ident: &Ident,
) -> Result<TokenStream> {
    let ctx = EnumGenContext::new(input, data_enum, attrs, core_path, view_ident)?;
    let (mod_items, mod_outer_impls) = build_variant_module_items(&ctx)?;
    let variants_list_ty = build_variants_list_ty(&ctx);
    let base_enum_impl = gen_base_enum_impl(&ctx, &variants_list_ty);
    let base_check_impls = gen_base_check_impls(&ctx);
    let base_extract_impls: Vec<TokenStream> = ctx
        .variants
        .iter()
        .filter(|pv| !pv.is_opaque)
        .map(|pv| extract::gen_base_variant_extract(&ctx, pv))
        .collect();
    let base_has_variant_impls = gen_base_has_variant_impls(&ctx);
    let by_val_impls = if ctx.no_by_val {
        TokenStream::new()
    } else {
        by_val::gen_by_val_impls(&ctx, &variants_list_ty)
    };

    let enum_ident = ctx.enum_ident;
    let vis = ctx.vis;
    let mod_ident = &ctx.mod_ident;
    let mod_doc = format!(
        "Variant markers, payload views, and projection operator namespace for enum `{enum_ident}`."
    );

    Ok(quote! {
        #[doc = #mod_doc]
        #[allow(deprecated, non_camel_case_types, non_snake_case)]
        #vis mod #mod_ident {
            #(#mod_items)*
        }

        #(#mod_outer_impls)*
        #base_enum_impl
        #(#base_check_impls)*
        #(#base_extract_impls)*
        #(#base_has_variant_impls)*
        #by_val_impls
    })
}

fn build_variant_module_items(
    ctx: &EnumGenContext<'_>,
) -> Result<(Vec<TokenStream>, Vec<TokenStream>)> {
    let enum_ident = ctx.enum_ident;
    let child_vis = &ctx.child_vis;
    let core_path = ctx.core_path;
    let mod_ident = &ctx.mod_ident;

    let enum_marker_doc = format!(
        "Enum family marker for `{enum_ident}` (without generic parameters for polymorphic reuse across instantiations)."
    );
    let mut mod_items = vec![quote! {
        #[doc = #enum_marker_doc]
        #[derive(
            ::core::fmt::Debug,
            ::core::clone::Clone,
            ::core::marker::Copy,
            ::core::cmp::PartialEq,
            ::core::cmp::Eq,
            ::core::cmp::PartialOrd,
            ::core::cmp::Ord,
            ::core::hash::Hash,
            ::core::default::Default,
        )]
        #child_vis struct Enum;
    }];
    let mut outer_impls = Vec::new();
    let mut seen_mod_items: HashSet<String> = HashSet::from([String::from("Enum")]);

    for pv in &ctx.variants {
        let v_ident = pv.ident;
        if !seen_mod_items.insert(strip_raw_ident(v_ident)) {
            return Err(Error::new(
                v_ident.span(),
                format!(
                    "variant `{v_ident}` collides with another generated item in module `{mod_ident}`"
                ),
            ));
        }
        let idx = pv.index;
        let slot_ty = peano_index(core_path, idx);
        let v_doc = format!("Variant marker for `{enum_ident}::{v_ident}` (slot {idx}).");

        mod_items.push(quote! {
            #[doc = #v_doc]
            #[derive(
                ::core::fmt::Debug,
                ::core::clone::Clone,
                ::core::marker::Copy,
                ::core::cmp::PartialEq,
                ::core::cmp::Eq,
                ::core::cmp::PartialOrd,
                ::core::cmp::Ord,
                ::core::hash::Hash,
                ::core::default::Default,
            )]
            #child_vis struct #v_ident;
        });

        outer_impls.push(quote! {
            #[allow(deprecated)]
            impl #core_path::pure::variant::Variant for #mod_ident::#v_ident {
                type Enum = #mod_ident::Enum;
                type Index = #slot_ty;
            }
        });

        if let VariantKind::Named {
            all_fields,
            fields_ty_ident,
            payload_view_ident,
            payload_mod_ident,
        } = &pv.kind
        {
            let has_visible_fields =
                !pv.is_opaque && all_fields.iter().any(|(_, _, is_opaque)| !*is_opaque);
            check_named_variant_collisions(
                &mut seen_mod_items,
                v_ident,
                mod_ident,
                has_visible_fields,
                fields_ty_ident,
                payload_view_ident,
                payload_mod_ident,
            )?;
            let (payload_mod, payload_impls) = named_payload::gen_named_variant_payload_items(
                ctx,
                v_ident,
                all_fields,
                pv.is_opaque,
                pv.has_any_opaque_field(),
                fields_ty_ident,
                payload_view_ident,
                payload_mod_ident,
            )?;
            mod_items.push(payload_mod);
            outer_impls.push(payload_impls);
        }
    }

    Ok((mod_items, outer_impls))
}

fn check_named_variant_collisions(
    seen: &mut HashSet<String>,
    v_ident: &Ident,
    mod_ident: &Ident,
    has_visible_fields: bool,
    fields_ty_ident: &Ident,
    payload_view_ident: &Ident,
    payload_mod_ident: &Ident,
) -> Result<()> {
    if !seen.insert(strip_raw_ident(fields_ty_ident)) {
        return Err(Error::new(
            v_ident.span(),
            format!(
                "generated fields struct `{fields_ty_ident}` collides with another item in module `{mod_ident}`"
            ),
        ));
    }
    if has_visible_fields {
        if !seen.insert(strip_raw_ident(payload_view_ident)) {
            return Err(Error::new(
                v_ident.span(),
                format!(
                    "generated payload view `{payload_view_ident}` collides with another item in module `{mod_ident}`"
                ),
            ));
        }
        if !seen.insert(strip_raw_ident(payload_mod_ident)) {
            return Err(Error::new(
                v_ident.span(),
                format!(
                    "generated payload module `{payload_mod_ident}` collides with another item in module `{mod_ident}`"
                ),
            ));
        }
    }
    Ok(())
}

fn build_variants_list_ty(ctx: &EnumGenContext<'_>) -> TokenStream {
    let core_path = ctx.core_path;
    let mod_ident = &ctx.mod_ident;
    let mut list_ty = quote!(#core_path::pure::variant::Nil);
    for pv in ctx.variants.iter().rev() {
        let v_ident = pv.ident;
        let raw_payload = raw_payload_type(pv, mod_ident);
        list_ty = quote! {
            #core_path::pure::variant::VariantList<#mod_ident::#v_ident, #raw_payload, #list_ty>
        };
    }
    list_ty
}

/// Generates the compile-time variant list and slot verification body shared by `BaseEnum` and
/// `HasVariants`, preventing `#[refine(crate = ...)]` from spoofing `VariantList`/`Nil`/`Variant`.
fn gen_variants_verify_body(ctx: &EnumGenContext<'_>, trait_path: &TokenStream) -> TokenStream {
    let mod_ident = &ctx.mod_ident;
    let mut cons_stmts = Vec::with_capacity(ctx.variants.len());
    for pv in ctx.variants.iter().rev() {
        let v_ident = pv.ident;
        let raw_payload = raw_payload_type(pv, mod_ident);
        cons_stmts.push(quote! {
            let __fy_list = <Self as #trait_path>::__fy_macro_cons::<
                #mod_ident::#v_ident,
                #raw_payload,
                _,
            >(__fy_list);
        });
    }
    let mut slot_stmts = Vec::with_capacity(ctx.variants.len());
    if let Some(first) = ctx.variants.first() {
        let first_ident = first.ident;
        slot_stmts.push(quote! {
            <Self as #trait_path>::__fy_macro_assert_slot_zero::<#mod_ident::#first_ident>();
        });
    }
    for pair in ctx.variants.windows(2) {
        let prev_ident = pair[0].ident;
        let curr_ident = pair[1].ident;
        slot_stmts.push(quote! {
            <Self as #trait_path>::__fy_macro_assert_slot_next::<
                #mod_ident::#prev_ident,
                #mod_ident::#curr_ident,
            >();
        });
    }
    quote! {
        let __fy_list = <Self as #trait_path>::__fy_macro_nil();
        #(#cons_stmts)*
        <Self as #trait_path>::__fy_macro_finish_variants(__fy_list);
        #(#slot_stmts)*
    }
}

fn gen_base_enum_impl(ctx: &EnumGenContext<'_>, variants_list_ty: &TokenStream) -> TokenStream {
    let (_, ty_generics, _) = ctx.split_generics();
    let view_impl_generics = ctx.view_impl_generics();
    let view_where = &ctx.view_where;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let mod_ident = &ctx.mod_ident;
    let trait_path = quote!(#core_path::pure::variant::BaseEnum);
    let verify_body = gen_variants_verify_body(ctx, &trait_path);
    quote! {
        // SAFETY: `#variants_list_ty` lists every reachable variant of `#enum_ident` in declaration
        // order without duplicates, with slots aligned 1-to-1 with `Variant::Index`.
        #[allow(deprecated)]
        unsafe impl #view_impl_generics #trait_path
            for #view_ident #ty_generics #view_where
        {
            type Enum = #mod_ident::Enum;
            type Variants = #variants_list_ty;

            #[doc(hidden)]
            fn __fy_macro_verify() {
                #verify_body
            }
        }
    }
}

fn gen_base_check_impls(ctx: &EnumGenContext<'_>) -> Vec<TokenStream> {
    let (_, ty_generics, _) = ctx.split_generics();
    let view_impl_generics = ctx.view_impl_generics();
    let view_where = &ctx.view_where;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let mod_ident = &ctx.mod_ident;
    let enum_ident = ctx.enum_ident;

    ctx.variants
        .iter()
        .map(|pv| {
            let v_ident = pv.ident;
            let check_pat = variant_wildcard_pattern(enum_ident, pv);
            quote! {
                // SAFETY: Inspects only the enum's immutable discriminant without touching any
                // payload; always terminates without side effects.
                #[allow(deprecated, unreachable_code)]
                unsafe impl #view_impl_generics #core_path::pure::variant::BaseVariantCheck<#mod_ident::#v_ident>
                    for #view_ident #ty_generics #view_where
                {
                    #[inline]
                    fn is_variant_base(&self) -> ::core::primitive::bool {
                        ::core::matches!(&self.0, #check_pat)
                    }
                }
            }
        })
        .collect()
}

fn gen_base_has_variant_impls(ctx: &EnumGenContext<'_>) -> Vec<TokenStream> {
    let (_, ty_generics, _) = ctx.split_generics();
    let view_impl_generics = ctx.view_impl_generics();
    let view_where = &ctx.view_where;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let mod_ident = &ctx.mod_ident;

    let mut impls: Vec<TokenStream> = ctx
        .variants
        .iter()
        .map(|pv| {
            let v_ident = pv.ident;
            quote! {
                // SAFETY: `Subset<IsVariant<...>, #view_ident>` statically witnesses that the
                // underlying enum is in variant `#v_ident`.
                #[allow(deprecated)]
                unsafe impl #view_impl_generics
                    #core_path::pure::variant::BaseHasVariant<
                        #mod_ident::#v_ident,
                        #core_path::subset::Subset<
                            #core_path::func::branch::IsVariant<#mod_ident::#v_ident>,
                            #view_ident #ty_generics,
                        >,
                    > for #view_ident #ty_generics #view_where
                {
                    #[doc(hidden)]
                    fn __fy_macro_verify() {
                        <Self as #core_path::pure::variant::BaseHasVariant<
                            #mod_ident::#v_ident,
                            #core_path::subset::Subset<
                                #core_path::func::branch::IsVariant<#mod_ident::#v_ident>,
                                #view_ident #ty_generics,
                            >,
                        >>::__fy_macro_assert_is_variant();
                    }
                }
            }
        })
        .collect();

    // Complementary monotonic inheritance for two-variant enums: `NotVariant<V1>` implies `V0` and
    // vice versa (matching built-in `Option` / `Result`).
    if let [v0, v1] = ctx.variants.as_slice() {
        let v0_ident = v0.ident;
        let v1_ident = v1.ident;
        for (target, excluded) in [(v0_ident, v1_ident), (v1_ident, v0_ident)] {
            impls.push(quote! {
                // SAFETY: A two-variant enum has only two variants, so excluding `#excluded`
                // (`NotVariant`) logically implies the value is in `#target`.
                #[allow(deprecated)]
                unsafe impl #view_impl_generics
                    #core_path::pure::variant::BaseHasVariant<
                        #mod_ident::#target,
                        #core_path::subset::Subset<
                            #core_path::func::branch::NotVariant<#mod_ident::#excluded>,
                            #view_ident #ty_generics,
                        >,
                    > for #view_ident #ty_generics #view_where
                {
                    #[doc(hidden)]
                    fn __fy_macro_verify() {
                        <Self as #core_path::pure::variant::BaseHasVariant<
                            #mod_ident::#target,
                            #core_path::subset::Subset<
                                #core_path::func::branch::NotVariant<#mod_ident::#excluded>,
                                #view_ident #ty_generics,
                            >,
                        >>::__fy_macro_assert_not_variant::<#mod_ident::#excluded>();
                    }
                }
            });
        }
    }

    impls.push(gen_outer_subset_has_variant_impl(ctx));
    impls
}

fn gen_outer_subset_has_variant_impl(ctx: &EnumGenContext<'_>) -> TokenStream {
    let (_, ty_generics, _) = ctx.split_generics();
    let view_where = &ctx.view_where;
    let core_path = ctx.core_path;
    let view_ident = ctx.view_ident;
    let v_param = ctx.generic_params.fresh_type_ident("__FyV");
    let p_param = ctx.generic_params.fresh_type_ident("__FyP");
    let inner_param = ctx.generic_params.fresh_type_ident("__FyInner");

    // Recursive monotonic inheritance through outer `Subset` layers (a single generic impl, zero
    // orphan conflicts).
    let mono_params = impl_params_with_extra_types(
        &ctx.view_generics,
        &[quote!(#v_param), quote!(#p_param), quote!(#inner_param)],
    );
    let mono_where = merge_where_clause(
        view_where.as_ref(),
        vec![
            syn::parse_quote!(
                #v_param: #core_path::pure::variant::Variant<
                    Enum = <Self as #core_path::pure::variant::BaseEnum>::Enum
                >
            ),
            syn::parse_quote!(
                #inner_param: ?::core::marker::Sized
                    + #core_path::pure::view::HasView
                    + #core_path::pure::ty::HasBase<Base = Self>
            ),
            syn::parse_quote!(Self: #core_path::pure::variant::BaseHasVariant<#v_param, #inner_param>),
            syn::parse_quote!(#p_param: #core_path::pure::pred::PredOnView<#inner_param>),
        ],
    );
    quote! {
        // SAFETY: The inner `#inner_param` already witnesses variant `#v_param`, and wrapping in
        // an outer `Subset` does not alter the underlying variant identity.
        #[allow(deprecated)]
        unsafe impl #mono_params
            #core_path::pure::variant::BaseHasVariant<
                #v_param,
                #core_path::subset::Subset<#p_param, #inner_param>,
            > for #view_ident #ty_generics
        #mono_where
        {
            #[doc(hidden)]
            fn __fy_macro_verify() {
                <Self as #core_path::pure::variant::BaseHasVariant<
                    #v_param,
                    #core_path::subset::Subset<#p_param, #inner_param>,
                >>::__fy_macro_assert_outer_subset::<#p_param, #inner_param>();
            }
        }
    }
}
