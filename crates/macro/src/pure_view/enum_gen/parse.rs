//! Enum variant parsing and helper pattern construction:
//! normalizes variant shapes, checks raw identifier `r#Enum` collisions, performs `Self`
//! substitution, and builds payload types and wildcard patterns.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DataEnum, Error, Fields, Ident, Result, Type, Variant, WhereClause};

use crate::attr::MemberAttrs;
use crate::util::{replace_self_in_type_with_where, strip_raw_ident, to_snake_case_ident};

/// Internal representation of a single parsed enum variant.
pub(super) struct ParsedVariant<'a> {
    pub(super) index: usize,
    pub(super) ident: &'a Ident,
    pub(super) is_opaque: bool,
    pub(super) kind: VariantKind<'a>,
}

/// Classification of enum variant payload shapes (all field types already have recursive `Self`
/// substitution applied).
pub(super) enum VariantKind<'a> {
    Unit {
        brace_syntax: bool,
        paren_syntax: bool,
    },
    SingleTuple {
        ty: Type,
    },
    MultiTuple {
        tys: Vec<Type>,
    },
    Named {
        all_fields: Vec<(&'a Ident, Type, bool)>,
        fields_ty_ident: Ident,
        payload_view_ident: Ident,
        payload_mod_ident: Ident,
    },
}

/// Parses all enum variants and validates naming and attribute constraints.
pub(super) fn parse_variants<'a>(
    data_enum: &'a DataEnum,
    self_ty: &Type,
    where_clause: Option<&WhereClause>,
) -> Result<Vec<ParsedVariant<'a>>> {
    let mut out = Vec::with_capacity(data_enum.variants.len());
    for (index, variant) in data_enum.variants.iter().enumerate() {
        out.push(parse_single_variant(index, variant, self_ty, where_clause)?);
    }
    Ok(out)
}

fn parse_single_variant<'a>(
    index: usize,
    variant: &'a Variant,
    self_ty: &Type,
    where_clause: Option<&WhereClause>,
) -> Result<ParsedVariant<'a>> {
    let v_ident = &variant.ident;
    if strip_raw_ident(v_ident) == "Enum" {
        return Err(Error::new(
            v_ident.span(),
            "variant name `Enum` collides with the generated enum family marker `Enum`",
        ));
    }
    let v_attrs = MemberAttrs::parse(&variant.attrs)?;

    match &variant.fields {
        Fields::Unit => Ok(ParsedVariant {
            index,
            ident: v_ident,
            is_opaque: v_attrs.opaque,
            kind: VariantKind::Unit {
                brace_syntax: false,
                paren_syntax: false,
            },
        }),
        Fields::Unnamed(unnamed) => parse_unnamed_variant(
            index,
            v_ident,
            v_attrs.opaque,
            unnamed,
            self_ty,
            where_clause,
        ),
        Fields::Named(named) => {
            parse_named_variant(index, v_ident, v_attrs.opaque, named, self_ty, where_clause)
        }
    }
}

fn parse_unnamed_variant<'a>(
    index: usize,
    v_ident: &'a Ident,
    variant_opaque: bool,
    unnamed: &'a syn::FieldsUnnamed,
    self_ty: &Type,
    where_clause: Option<&WhereClause>,
) -> Result<ParsedVariant<'a>> {
    if unnamed.unnamed.is_empty() {
        return Ok(ParsedVariant {
            index,
            ident: v_ident,
            is_opaque: variant_opaque,
            kind: VariantKind::Unit {
                brace_syntax: false,
                paren_syntax: true,
            },
        });
    }
    if unnamed.unnamed.len() == 1 {
        let f = &unnamed.unnamed[0];
        let f_attrs = MemberAttrs::parse(&f.attrs)?;
        return Ok(ParsedVariant {
            index,
            ident: v_ident,
            is_opaque: variant_opaque || f_attrs.opaque,
            kind: VariantKind::SingleTuple {
                ty: replace_self_in_type_with_where(&f.ty, self_ty, where_clause),
            },
        });
    }
    let mut tys = Vec::with_capacity(unnamed.unnamed.len());
    for f in &unnamed.unnamed {
        let f_attrs = MemberAttrs::parse(&f.attrs)?;
        if f_attrs.opaque && !variant_opaque {
            return Err(Error::new(
                f_attrs.opaque_span.unwrap_or_else(|| v_ident.span()),
                "for multi-field tuple variants, place `#[refine(opaque)]` on the variant itself or use a named-field variant to hide individual fields",
            ));
        }
        tys.push(replace_self_in_type_with_where(
            &f.ty,
            self_ty,
            where_clause,
        ));
    }
    Ok(ParsedVariant {
        index,
        ident: v_ident,
        is_opaque: variant_opaque,
        kind: VariantKind::MultiTuple { tys },
    })
}

fn parse_named_variant<'a>(
    index: usize,
    v_ident: &'a Ident,
    variant_opaque: bool,
    named: &'a syn::FieldsNamed,
    self_ty: &Type,
    where_clause: Option<&WhereClause>,
) -> Result<ParsedVariant<'a>> {
    if named.named.is_empty() {
        return Ok(ParsedVariant {
            index,
            ident: v_ident,
            is_opaque: variant_opaque,
            kind: VariantKind::Unit {
                brace_syntax: true,
                paren_syntax: false,
            },
        });
    }
    let mut all_fields = Vec::with_capacity(named.named.len());
    for f in &named.named {
        let f_attrs = MemberAttrs::parse(&f.attrs)?;
        if let Some(f_ident) = &f.ident {
            all_fields.push((
                f_ident,
                replace_self_in_type_with_where(&f.ty, self_ty, where_clause),
                variant_opaque || f_attrs.opaque,
            ));
        }
    }
    let snake_v = to_snake_case_ident(v_ident);
    let snake_raw = strip_raw_ident(&snake_v);
    let snake_trimmed = snake_raw.trim_end_matches('_');
    let mod_prefix = if snake_trimmed.is_empty() {
        snake_raw.as_str()
    } else {
        snake_trimmed
    };
    let fields_ty_ident = format_ident!("{v_ident}Fields", span = v_ident.span());
    let payload_view_ident = format_ident!("{v_ident}View", span = v_ident.span());
    let payload_mod_ident = format_ident!("{mod_prefix}_view", span = v_ident.span());
    Ok(ParsedVariant {
        index,
        ident: v_ident,
        is_opaque: variant_opaque,
        kind: VariantKind::Named {
            all_fields,
            fields_ty_ident,
            payload_view_ident,
            payload_mod_ident,
        },
    })
}

impl ParsedVariant<'_> {
    /// Returns whether this variant itself or any of its fields is marked `#[refine(opaque)]`
    /// (used to forbid by-value `VariantExtract` from leaking hidden fields).
    pub(super) fn has_any_opaque_field(&self) -> bool {
        if self.is_opaque {
            return true;
        }
        match &self.kind {
            VariantKind::Named { all_fields, .. } => {
                all_fields.iter().any(|(_, _, is_opaque)| *is_opaque)
            }
            _ => false,
        }
    }
}

/// Returns the raw payload type of a variant (shared by `VariantList`, `VariantExtract`, and
/// `VariantInject`).
pub(super) fn raw_payload_type(pv: &ParsedVariant<'_>, mod_ident: &Ident) -> TokenStream {
    match &pv.kind {
        VariantKind::Unit { .. } => quote!(()),
        VariantKind::SingleTuple { ty } => quote!(#ty),
        VariantKind::MultiTuple { tys } => quote!((#(#tys),*)),
        VariantKind::Named {
            all_fields,
            fields_ty_ident,
            ..
        } => {
            let tys: Vec<&Type> = all_fields.iter().map(|(_, ty, _)| ty).collect();
            quote!(#mod_ident::#fields_ty_ident<#(#tys),*>)
        }
    }
}

/// Returns a wildcard pattern matching only the variant discriminant (never binding or touching
/// any payload).
pub(super) fn variant_wildcard_pattern(enum_ident: &Ident, pv: &ParsedVariant<'_>) -> TokenStream {
    let v_ident = pv.ident;
    match &pv.kind {
        VariantKind::Unit {
            brace_syntax,
            paren_syntax,
        } => {
            if *brace_syntax {
                quote!(#enum_ident::#v_ident {})
            } else if *paren_syntax {
                quote!(#enum_ident::#v_ident())
            } else {
                quote!(#enum_ident::#v_ident)
            }
        }
        VariantKind::SingleTuple { .. } | VariantKind::MultiTuple { .. } => {
            quote!(#enum_ident::#v_ident(..))
        }
        VariantKind::Named { .. } => quote!(#enum_ident::#v_ident { .. }),
    }
}
