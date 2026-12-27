//! Struct code generation for `#[derive(PureView)]`:
//! - Named structs: generates a field projection module and `BaseFunc`-forwarding named projection
//!   operators using the intersection of container and field visibility (private fields never leak);
//! - Tuple structs: generates positional `BaseFunc<Proj<I>, &'a View>` impls for non-`opaque`
//!   fields whose visibility is compatible with the container (strictly more private slots are
//!   skipped automatically);
//! - Unit structs: emits only the transparent view and base identity without extra field
//!   projections.

use std::collections::HashSet;

use proc_macro2::TokenStream;
use quote::quote;
use syn::{DataStruct, DeriveInput, Error, Fields, Ident, Index, Path, Result, WherePredicate};

use crate::attr::{ContainerAttrs, MemberAttrs};
use crate::util::{
    GenericParamNames, child_module_vis, effective_field_vis, generics_for_view,
    impl_params_with_lifetime, is_tuple_field_vis_exposed, merge_where_clause,
    replace_self_in_type_with_where, resolve_module_ident, self_type_from_input, strip_raw_ident,
    to_upper_camel_ident, type_mentions_type_or_const_param,
};

/// Expands struct field projection code.
pub(crate) fn expand(
    input: &DeriveInput,
    data_struct: &DataStruct,
    attrs: &ContainerAttrs,
    core_path: &Path,
    view_ident: &Ident,
) -> Result<TokenStream> {
    match &data_struct.fields {
        Fields::Named(fields_named) => {
            expand_named_struct(input, fields_named, attrs, core_path, view_ident)
        }
        Fields::Unnamed(fields_unnamed) => {
            expand_tuple_struct(input, fields_unnamed, core_path, view_ident)
        }
        Fields::Unit => Ok(TokenStream::new()),
    }
}

/// Named structs: generates `<snake_mod>::<CamelField>` named projection operators and `BaseFunc`
/// bindings.
///
/// All `impl` blocks are emitted at the host's sibling scope (depth 0) using the original
/// `#core_path`, ensuring `::fy_refine_core`, unprefixed external crate names like
/// `fy_refine_core`, and function-local aliases all resolve natively.
fn expand_named_struct(
    input: &DeriveInput,
    fields_named: &syn::FieldsNamed,
    attrs: &ContainerAttrs,
    core_path: &Path,
    view_ident: &Ident,
) -> Result<TokenStream> {
    let ident = &input.ident;
    let vis = &input.vis;
    let mod_ident = resolve_module_ident(ident, view_ident, attrs.module_ident.as_ref())?;
    let mod_doc =
        format!("Pure observation projection operator namespace for named fields of `{ident}`.");

    let self_ty = self_type_from_input(input);
    let generic_params = GenericParamNames::from_generics(&input.generics);
    let (_, ty_generics, orig_where) = input.generics.split_for_impl();
    let view_generics = generics_for_view(&input.generics, &self_ty);
    let lt = generic_params.fresh_lifetime("__fy_a");
    let impl_params = impl_params_with_lifetime(&view_generics, &lt);

    let mut seen_op_names = HashSet::new();
    let mut mod_items = Vec::new();
    let mut outer_impls = Vec::new();

    for field in &fields_named.named {
        let field_attrs = MemberAttrs::parse(&field.attrs)?;
        if field_attrs.opaque {
            continue;
        }
        let Some(field_ident) = &field.ident else {
            continue;
        };
        let field_ty = replace_self_in_type_with_where(&field.ty, &self_ty, orig_where);
        let op_ident = to_upper_camel_ident(field_ident);
        let op_key = strip_raw_ident(&op_ident);
        if !seen_op_names.insert(op_key) {
            return Err(Error::new(
                field_ident.span(),
                format!(
                    "field `{field_ident}` maps to duplicate projection operator name `{op_ident}`"
                ),
            ));
        }

        let eff_vis = effective_field_vis(vis, &field.vis);
        let op_vis = child_module_vis(&eff_vis);
        let op_doc = format!(
            "Pure observation projection operator for field `{field_ident}` of struct `{ident}`."
        );
        mod_items.push(quote! {
            #[doc = #op_doc]
            #[derive(::core::fmt::Debug)]
            #op_vis struct #op_ident(());
        });

        outer_impls.push(quote! {
            // SAFETY: Reduces to the root view via `HasView` and `HasBase::as_base`, then
            // forwards to `BaseFunc`, reading only the canonical read-only view of the
            // non-`opaque` field; always terminates without side effects and penetrates nested
            // `Subset` layers automatically.
            #[allow(deprecated)]
            unsafe impl<'__fy_a, __FyT: ?::core::marker::Sized + #core_path::pure::view::HasView>
                #core_path::pure::func::PureFunc<&'__fy_a __FyT> for #mod_ident::#op_ident
            where
                __FyT::View: #core_path::pure::ty::HasBase,
                <__FyT::View as #core_path::pure::ty::HasBase>::Base:
                    #core_path::pure::func::BaseFunc<
                        #mod_ident::#op_ident,
                        &'__fy_a <__FyT::View as #core_path::pure::ty::HasBase>::Base,
                    >,
            {
                type Output = <<__FyT::View as #core_path::pure::ty::HasBase>::Base as
                    #core_path::pure::func::BaseFunc<
                        #mod_ident::#op_ident,
                        &'__fy_a <__FyT::View as #core_path::pure::ty::HasBase>::Base,
                    >>::Output;

                #[inline]
                fn call(input: &'__fy_a __FyT) -> Self::Output {
                    <Self as #core_path::pure::func::PureFunc<&'__fy_a __FyT>>::__fy_macro_forward_base_func::<
                        __FyT,
                        Self,
                    >(input)
                }
            }
        });

        let mut extra_preds: Vec<WherePredicate> = Vec::new();
        if type_mentions_type_or_const_param(&field_ty, &generic_params) {
            extra_preds.push(syn::parse_quote!(#field_ty: #core_path::pure::view::HasView));
        }
        let merged_where = merge_where_clause(view_generics.where_clause.as_ref(), extra_preds);

        outer_impls.push(quote! {
            // SAFETY: Projects only field `#field_ident` and reduces it via `HasView::view` to its
            // canonical read-only view without touching any other field; always terminates without
            // side effects and supports non-`'static` lifetimes.
            #[allow(deprecated, non_camel_case_types, unreachable_code)]
            unsafe impl #impl_params
                #core_path::pure::func::BaseFunc<#mod_ident::#op_ident, &#lt #view_ident #ty_generics>
                for #view_ident #ty_generics
            #merged_where
            {
                type Output = &#lt <#field_ty as #core_path::pure::view::HasView>::View;

                #[inline]
                fn call(input: &#lt #view_ident #ty_generics) -> Self::Output {
                    <Self as #core_path::pure::func::BaseFunc<
                        #mod_ident::#op_ident,
                        &#lt #view_ident #ty_generics,
                    >>::__fy_macro_view(&input.0.#field_ident)
                }
            }
        });
    }

    Ok(quote! {
        #[doc = #mod_doc]
        #[allow(deprecated, non_camel_case_types, non_snake_case)]
        #vis mod #mod_ident {
            #(#mod_items)*
        }

        #(#outer_impls)*
    })
}

/// Tuple structs: wires non-`opaque` fields whose visibility is compatible with the container into
/// `func::proj::Proj<I>`.
fn expand_tuple_struct(
    input: &DeriveInput,
    fields_unnamed: &syn::FieldsUnnamed,
    core_path: &Path,
    view_ident: &Ident,
) -> Result<TokenStream> {
    let self_ty = self_type_from_input(input);
    let generic_params = GenericParamNames::from_generics(&input.generics);
    let (_, ty_generics, orig_where) = input.generics.split_for_impl();
    let view_generics = generics_for_view(&input.generics, &self_ty);
    let lt = generic_params.fresh_lifetime("__fy_a");
    let impl_params = impl_params_with_lifetime(&view_generics, &lt);

    let mut impls = Vec::new();
    for (idx, field) in fields_unnamed.unnamed.iter().enumerate() {
        let field_attrs = MemberAttrs::parse(&field.attrs)?;
        if field_attrs.opaque || !is_tuple_field_vis_exposed(&input.vis, &field.vis) {
            continue;
        }
        let field_ty = replace_self_in_type_with_where(&field.ty, &self_ty, orig_where);
        let idx_member = Index::from(idx);

        let mut extra_preds: Vec<WherePredicate> = Vec::new();
        if type_mentions_type_or_const_param(&field_ty, &generic_params) {
            extra_preds.push(syn::parse_quote!(#field_ty: #core_path::pure::view::HasView));
        }
        let merged_where = merge_where_clause(view_generics.where_clause.as_ref(), extra_preds);

        impls.push(quote! {
            // SAFETY: Projects only tuple struct field `#idx` and reduces it via `HasView::view`
            // to its canonical read-only view without touching any other field; always terminates
            // without side effects and penetrates nested `Subset` layers automatically.
            #[allow(deprecated, non_camel_case_types, unreachable_code)]
            unsafe impl #impl_params
                #core_path::pure::func::BaseFunc<
                    #core_path::func::proj::Proj<#idx>,
                    &#lt #view_ident #ty_generics,
                > for #view_ident #ty_generics
            #merged_where
            {
                type Output = &#lt <#field_ty as #core_path::pure::view::HasView>::View;

                #[inline]
                fn call(input: &#lt #view_ident #ty_generics) -> Self::Output {
                    <Self as #core_path::pure::func::BaseFunc<
                        #core_path::func::proj::Proj<#idx>,
                        &#lt #view_ident #ty_generics,
                    >>::__fy_macro_assert_proj::<#idx>();
                    <Self as #core_path::pure::func::BaseFunc<
                        #core_path::func::proj::Proj<#idx>,
                        &#lt #view_ident #ty_generics,
                    >>::__fy_macro_view(&input.0.#idx_member)
                }
            }
        });
    }

    Ok(quote!(#(#impls)*))
}
