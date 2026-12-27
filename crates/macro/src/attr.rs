//! Parsing and validation for `#[refine(...)]` attributes.
//!
//! Supported attributes:
//! - **Container-level (`struct` / `enum`)**:
//!   - `#[refine(crate = path::to::fy_refine)]`: custom core or facade crate path (defaults to
//!     `::fy_refine`; supports relative aliases; use `::fy_refine_core` when depending on
//!     `fy-refine-core` standalone);
//!   - `#[refine(view = CustomView)]`: custom name for the generated transparent pure observation
//!     view struct (defaults to `<Name>View`);
//!   - `#[refine(module = custom_mod)]`: custom name for the generated field/variant namespace
//!     module (defaults to `snake_case` of the type name);
//!   - `#[refine(no_by_val)]`: enums only; skips generating by-value `HasVariants` /
//!     `VariantCheck` / `VariantExtract` / `VariantInject` (for enums with a custom `Drop`);
//!   - `#[refine(cross_carrier)]`: generic types only; enables cross-carrier heterogeneous
//!     generic comparison for `PureEq` / `PureOrd` (generating `BaseEq<View<R>, L, R>`,
//!     `PartialEq<Self<R>>`, `BaseOrd<View<R>, L, R>`, and `PartialOrd<Self<R>>`).
//! - **Variant-level (`enum` variants)**:
//!   - `#[refine(opaque)]`: suppresses pure observation and by-value payload extraction for the
//!     variant (still emits `BaseVariantCheck`/`VariantCheck`, variant marker, and `VariantInject`
//!     unless `no_by_val` is set, without emitting `BaseVariantExtract`/`VariantExtract`).
//! - **Field-level (`struct` / `enum` fields)**:
//!   - `#[refine(opaque)]`: excludes the field from pure observation projections, pure comparison,
//!     and pure hashing (for interior-mutable fields such as `Cell`, `RefCell`, or caches).

use proc_macro2::Span;
use syn::{Attribute, Data, Error, Fields, Generics, Ident, Path, Result};

/// Container-level `#[refine(...)]` configuration.
#[derive(Default)]
pub(crate) struct ContainerAttrs {
    /// Custom `fy_refine` / `fy_refine_core` path (defaults to `::fy_refine`).
    pub(crate) core_path: Option<Path>,
    /// Custom transparent view struct name (defaults to `<Name>View`).
    pub(crate) view_ident: Option<Ident>,
    /// Custom field/variant namespace module name (defaults to `snake_case(<Name>)`).
    pub(crate) module_ident: Option<Ident>,
    /// Whether to skip the by-value enum variant protocol (enums only; for enums with custom `Drop`).
    pub(crate) no_by_val: bool,
    /// Span where `no_by_val` appeared (for diagnostics when misused on structs).
    pub(crate) no_by_val_span: Option<Span>,
    /// Span where `module` appeared (for diagnostics when misused on tuple/unit structs).
    pub(crate) module_span: Option<Span>,
    /// Whether to enable cross-carrier heterogeneous generic comparison in `PureEq` / `PureOrd`.
    pub(crate) cross_carrier: bool,
    /// Span where `cross_carrier` appeared (for diagnostics when misused on non-generic types).
    pub(crate) cross_carrier_span: Option<Span>,
}

impl ContainerAttrs {
    /// Parses all container-level `#[refine(...)]` attributes on the target type.
    pub(crate) fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut parsed = Self::default();
        for attr in attrs {
            if !attr.path().is_ident("refine") {
                continue;
            }
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    if parsed.core_path.is_some() {
                        return Err(meta.error("duplicate `#[refine(crate = ...)]` attribute"));
                    }
                    let value = meta.value()?;
                    parsed.core_path = Some(value.parse::<Path>()?);
                    Ok(())
                } else if meta.path.is_ident("view") {
                    if parsed.view_ident.is_some() {
                        return Err(meta.error("duplicate `#[refine(view = ...)]` attribute"));
                    }
                    let value = meta.value()?;
                    parsed.view_ident = Some(value.parse::<Ident>()?);
                    Ok(())
                } else if meta.path.is_ident("module") {
                    if parsed.module_ident.is_some() {
                        return Err(meta.error("duplicate `#[refine(module = ...)]` attribute"));
                    }
                    let span = meta.path.get_ident().map_or_else(Span::call_site, Ident::span);
                    let value = meta.value()?;
                    parsed.module_ident = Some(value.parse::<Ident>()?);
                    parsed.module_span = Some(span);
                    Ok(())
                } else if meta.path.is_ident("no_by_val") {
                    if parsed.no_by_val {
                        return Err(meta.error("duplicate `#[refine(no_by_val)]` attribute"));
                    }
                    parsed.no_by_val = true;
                    parsed.no_by_val_span = Some(
                        meta.path
                            .get_ident()
                            .map_or_else(Span::call_site, Ident::span),
                    );
                    Ok(())
                } else if meta.path.is_ident("cross_carrier") {
                    if parsed.cross_carrier {
                        return Err(meta.error("duplicate `#[refine(cross_carrier)]` attribute"));
                    }
                    parsed.cross_carrier = true;
                    parsed.cross_carrier_span = Some(
                        meta.path
                            .get_ident()
                            .map_or_else(Span::call_site, Ident::span),
                    );
                    Ok(())
                } else {
                    Err(meta.error(
                        "unsupported container `#[refine(...)]` option; expected one of `crate`, `view`, `module`, `no_by_val`, `cross_carrier`",
                    ))
                }
            })?;
        }
        Ok(parsed)
    }

    /// Returns the effective core/facade crate path (defaults to `::fy_refine`).
    pub(crate) fn core_path(&self) -> Path {
        self.core_path
            .clone()
            .unwrap_or_else(|| syn::parse_quote!(::fy_refine))
    }

    /// Validates container-level `#[refine(...)]` attributes against the container kind.
    pub(crate) fn validate_for_data(&self, data: &Data) -> Result<()> {
        match data {
            Data::Struct(ds) => {
                self.reject_enum_only_on_struct()?;
                if !matches!(ds.fields, Fields::Named(_)) {
                    self.reject_module_on_non_named_struct()?;
                }
                Ok(())
            }
            Data::Enum(_) | Data::Union(_) => Ok(()),
        }
    }

    /// Validates that `#[refine(cross_carrier)]` is only used on containers with at least one
    /// type or `const` generic parameter.
    pub(crate) fn validate_cross_carrier(&self, generics: &Generics) -> Result<()> {
        let has_type_or_const =
            generics.type_params().next().is_some() || generics.const_params().next().is_some();
        if let Some(span) = self.cross_carrier_span
            && !has_type_or_const
        {
            return Err(Error::new(
                span,
                "`#[refine(cross_carrier)]` requires at least one type or `const` generic parameter",
            ));
        }
        Ok(())
    }

    /// Rejects enum-only attributes used on structs.
    pub(crate) fn reject_enum_only_on_struct(&self) -> Result<()> {
        if let Some(span) = self.no_by_val_span {
            return Err(Error::new(
                span,
                "`#[refine(no_by_val)]` is only supported on enums",
            ));
        }
        Ok(())
    }

    /// Rejects `module = ...` on tuple or unit structs.
    pub(crate) fn reject_module_on_non_named_struct(&self) -> Result<()> {
        if let Some(span) = self.module_span {
            return Err(Error::new(
                span,
                "`#[refine(module = ...)]` is only supported on named structs and enums",
            ));
        }
        Ok(())
    }
}

/// Rejects `#[repr(packed)]` types during macro parsing to avoid exposing confusing `E0793`
/// unaligned field reference errors.
pub(crate) fn reject_packed_repr(attrs: &[Attribute], macro_name: &str) -> Result<()> {
    for attr in attrs {
        if !attr.path().is_ident("repr") {
            continue;
        }
        let mut packed_span: Option<Span> = None;
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("packed") {
                packed_span = Some(
                    meta.path
                        .get_ident()
                        .map_or_else(Span::call_site, Ident::span),
                );
            }
            if meta.input.peek(syn::token::Paren) {
                let _ = meta.input.parse::<proc_macro2::Group>()?;
            }
            Ok(())
        })?;
        if let Some(span) = packed_span {
            return Err(Error::new(
                span,
                format!(
                    "`#[derive({macro_name})]` does not support `#[repr(packed)]` types because pure field observation borrows fields by reference"
                ),
            ));
        }
    }
    Ok(())
}

/// Field-level / variant-level `#[refine(...)]` configuration.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct MemberAttrs {
    /// Whether to exclude the member from pure observation view extraction, pure comparison, and
    /// pure hashing.
    pub(crate) opaque: bool,
    /// Span of the `opaque` flag.
    pub(crate) opaque_span: Option<Span>,
}

impl MemberAttrs {
    /// Parses all `#[refine(...)]` attributes on a field or variant.
    pub(crate) fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut parsed = Self::default();
        for attr in attrs {
            if !attr.path().is_ident("refine") {
                continue;
            }
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("opaque") {
                    if parsed.opaque {
                        return Err(meta.error("duplicate `#[refine(opaque)]` attribute"));
                    }
                    parsed.opaque = true;
                    parsed.opaque_span = Some(
                        meta.path
                            .get_ident()
                            .map_or_else(Span::call_site, Ident::span),
                    );
                    Ok(())
                } else {
                    Err(meta.error(
                        "unsupported field/variant `#[refine(...)]` option; expected `opaque`",
                    ))
                }
            })?;
        }
        Ok(parsed)
    }
}
