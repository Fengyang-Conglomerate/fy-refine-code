//! Expander for `#[derive(PureDrop)]`: statically rejects custom `impl Drop` and recursively checks
//! `PureDrop` across all fields (including `opaque` ones).

use proc_macro2::TokenStream;
use quote::quote;
use syn::{DeriveInput, Result};

use crate::util::{
    GenericParamNames, SplitBounds, generics_for_view, merge_where_clause, self_type_from_input,
};

use super::{collect_field_types, parse_and_validate};

/// Expands `#[derive(PureDrop)]`.
pub(crate) fn expand_pure_drop(input: &DeriveInput) -> Result<TokenStream> {
    let (attrs, data) = parse_and_validate(input, "PureDrop")?;
    let core_path = attrs.core_path();
    let ident = &input.ident;
    let self_ty = self_type_from_input(input);
    let (_, _, orig_where) = input.generics.split_for_impl();
    let field_tys = collect_field_types(&data, &self_ty, orig_where, false)?;
    let generic_params = GenericParamNames::from_generics(&input.generics);

    let bound = quote!(#core_path::pure::ty::PureDrop);
    let split = SplitBounds::build(&field_tys, &generic_params, &bound);
    let concrete_assert = split.concrete_assertion_block(&input.generics, &self_ty, &bound);

    let (impl_generics, ty_generics, orig_where) = input.generics.split_for_impl();
    let merged_where = merge_where_clause(orig_where, split.where_predicates);
    let guard_generics = generics_for_view(&input.generics, &self_ty);
    let (guard_impl_generics, _, guard_where) = guard_generics.split_for_impl();

    Ok(quote! {
        // SAFETY: The compile-time blanket `Drop` conflict guard proves this type has no custom
        // `impl Drop`, and all fields implement `PureDrop`, so dropping always terminates without
        // panicking or external side effects.
        #[allow(deprecated, non_camel_case_types)]
        unsafe impl #impl_generics #core_path::pure::ty::PureDrop
            for #ident #ty_generics #merged_where
        {}

        const _: () = {
            #[allow(dead_code)]
            trait __FyAssertNoCustomDrop {}
            #[allow(drop_bounds)]
            impl<__FyT: ?::core::marker::Sized + ::core::ops::Drop> __FyAssertNoCustomDrop for __FyT {}
            #[allow(deprecated, non_camel_case_types)]
            impl #guard_impl_generics __FyAssertNoCustomDrop for #ident #ty_generics #guard_where {}
            #concrete_assert
        };
    })
}
