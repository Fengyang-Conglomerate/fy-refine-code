//! Dispatcher for orthogonal purity-contract derive macros:
//! - [`mod@drop`]: statically forbids custom `impl Drop` and recursively generates `PureDrop`
//!   across all fields;
//! - [`clone`]: generates field-by-field `Clone` together with `PureClone` (preventing custom
//!   impure `Clone`);
//! - [`eq`]: ignores `#[refine(opaque)]` fields and generates `BaseEq` (anchored on the view)
//!   together with consistent `PartialEq` + `Eq`;
//! - [`ord`]: ignores `#[refine(opaque)]` fields and generates `BaseOrd` (anchored on the view)
//!   together with consistent `PartialOrd` + `Ord`;
//! - [`hash`]: ignores `#[refine(opaque)]` fields and generates `BaseHash` (anchored on the view)
//!   together with consistent `Hash`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Data, DataEnum, DataStruct, DeriveInput, Error, Fields, Ident, Result, Type, WhereClause,
};

use crate::attr::{ContainerAttrs, MemberAttrs};
use crate::util::replace_self_in_type_with_where;

mod clone;
mod drop;
mod eq;
mod hash;
mod ord;

pub(crate) use clone::expand_pure_clone;
pub(crate) use drop::expand_pure_drop;
pub(crate) use eq::expand_pure_eq;
pub(crate) use hash::expand_pure_hash;
pub(crate) use ord::expand_pure_ord;

/// Supported container shapes after rejecting `union`, eliminating `unreachable!()` branches in
/// sub-generators.
pub(super) enum SupportedData<'a> {
    Struct(&'a DataStruct),
    Enum(&'a DataEnum),
}

impl<'a> SupportedData<'a> {
    pub(super) fn from_input(input: &'a DeriveInput, macro_name: &str) -> Result<Self> {
        match &input.data {
            Data::Struct(ds) => Ok(Self::Struct(ds)),
            Data::Enum(de) => Ok(Self::Enum(de)),
            Data::Union(_) => Err(Error::new(
                input.ident.span(),
                format!("`#[derive({macro_name})]` does not support unions"),
            )),
        }
    }
}

/// Parses and validates container-level attributes (also rejecting `union` and misused
/// `no_by_val` / `module` / `cross_carrier` attributes).
pub(super) fn parse_and_validate<'a>(
    input: &'a DeriveInput,
    macro_name: &str,
) -> Result<(ContainerAttrs, SupportedData<'a>)> {
    let data = SupportedData::from_input(input, macro_name)?;
    let attrs = ContainerAttrs::parse(&input.attrs)?;
    attrs.validate_for_data(&input.data)?;
    attrs.validate_cross_carrier(&input.generics)?;
    Ok((attrs, data))
}

/// Collects all field types of a struct or enum with recursive `Self` substitution (skipping
/// `#[refine(opaque)]` variants and fields when `skip_opaque` is `true`).
pub(super) fn collect_field_types(
    data: &SupportedData<'_>,
    self_ty: &Type,
    where_clause: Option<&WhereClause>,
    skip_opaque: bool,
) -> Result<Vec<Type>> {
    let mut tys = Vec::new();
    match data {
        SupportedData::Struct(ds) => {
            for field in &ds.fields {
                let fa = MemberAttrs::parse(&field.attrs)?;
                if skip_opaque && fa.opaque {
                    continue;
                }
                tys.push(replace_self_in_type_with_where(
                    &field.ty,
                    self_ty,
                    where_clause,
                ));
            }
        }
        SupportedData::Enum(de) => {
            for variant in &de.variants {
                let va = MemberAttrs::parse(&variant.attrs)?;
                if skip_opaque && va.opaque {
                    continue;
                }
                for field in &variant.fields {
                    let fa = MemberAttrs::parse(&field.attrs)?;
                    if skip_opaque && fa.opaque {
                        continue;
                    }
                    tys.push(replace_self_in_type_with_where(
                        &field.ty,
                        self_ty,
                        where_clause,
                    ));
                }
            }
        }
    }
    Ok(tys)
}

/// Builds a wildcard match pattern for an enum variant that ignores all fields without touching
/// any payload.
pub(super) fn enum_variant_ignore_pat(enum_ident: &Ident, v: &syn::Variant) -> TokenStream {
    let v_ident = &v.ident;
    match &v.fields {
        Fields::Unit => quote!(#enum_ident::#v_ident),
        Fields::Unnamed(_) => quote!(#enum_ident::#v_ident(..)),
        Fields::Named(_) => quote!(#enum_ident::#v_ident { .. }),
    }
}
