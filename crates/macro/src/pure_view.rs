//! Primary dispatcher for `#[derive(PureView)]`: generates the transparent read-only view wrapper,
//! `IsBase`, and `HasView`, then delegates to [`struct_gen`] for struct field projections or
//! [`enum_gen`] for the enum variant protocol.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Error, Result};

use crate::attr::{ContainerAttrs, reject_packed_repr};
use crate::util::{generics_for_view, resolve_view_ident, self_type_from_input};

mod enum_gen;
mod struct_gen;

/// Expands `#[derive(PureView)]`.
pub(crate) fn expand(input: &DeriveInput) -> Result<TokenStream> {
    reject_packed_repr(&input.attrs, "PureView")?;
    let attrs = ContainerAttrs::parse(&input.attrs)?;
    attrs.validate_for_data(&input.data)?;
    attrs.validate_cross_carrier(&input.generics)?;
    let core_path = attrs.core_path();
    let ident = &input.ident;
    let vis = &input.vis;
    let view_ident = resolve_view_ident(ident, attrs.view_ident.as_ref())?;

    let view_wrapper = gen_view_wrapper(input, &core_path, &view_ident, vis);

    let extra = match &input.data {
        Data::Struct(data_struct) => {
            struct_gen::expand(input, data_struct, &attrs, &core_path, &view_ident)?
        }
        Data::Enum(data_enum) => {
            enum_gen::expand(input, data_enum, &attrs, &core_path, &view_ident)?
        }
        Data::Union(_) => {
            return Err(Error::new(
                ident.span(),
                "`#[derive(PureView)]` does not support unions",
            ));
        }
    };

    Ok(quote! {
        #view_wrapper
        #extra
    })
}

/// Generates the transparent read-only view wrapper struct along with its `Debug`, `IsBase`, and
/// `HasView` implementations.
fn gen_view_wrapper(
    input: &DeriveInput,
    core_path: &syn::Path,
    view_ident: &syn::Ident,
    vis: &syn::Visibility,
) -> TokenStream {
    let ident = &input.ident;
    let view_name_str = view_ident.to_string();
    let view_doc = format!("Read-only transparent pure observation view wrapper for `{ident}`.");

    let self_ty = self_type_from_input(input);
    let view_generics = generics_for_view(&input.generics, &self_ty);
    let view_params = view_generics.params.iter();
    let (view_impl_generics, _, view_where) = view_generics.split_for_impl();
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let view_decl = if view_generics.params.is_empty() {
        quote! {
            #[doc = #view_doc]
            #[allow(deprecated, non_camel_case_types)]
            #[repr(transparent)]
            #vis struct #view_ident(#ident #ty_generics) #view_where;
        }
    } else {
        quote! {
            #[doc = #view_doc]
            #[allow(deprecated, non_camel_case_types)]
            #[repr(transparent)]
            #vis struct #view_ident<#(#view_params),*>(#ident #ty_generics) #view_where;
        }
    };

    quote! {
        #view_decl

        #[allow(deprecated, non_camel_case_types)]
        impl #view_impl_generics ::core::fmt::Debug for #view_ident #ty_generics #view_where {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.write_str(#view_name_str)
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #impl_generics #core_path::pure::ty::IsBase for #ident #ty_generics #where_clause {}

        #[allow(deprecated, non_camel_case_types)]
        impl #view_impl_generics #core_path::pure::ty::IsBase for #view_ident #ty_generics #view_where {}

        // SAFETY: `#view_ident`'s `.0` field follows Rust's standard module privacy boundary
        // (inaccessible from external non-descendant modules); external access exposes only
        // non-`opaque` field views via macro-generated pure observation operators, and the view
        // itself is idempotent and canonical.
        #[allow(deprecated, non_camel_case_types)]
        unsafe impl #view_impl_generics #core_path::pure::view::HasView
            for #view_ident #ty_generics #view_where
        {
            type View = Self;

            #[inline]
            fn view(&self) -> &Self {
                self
            }
        }

        // SAFETY: `#view_ident` is a `#[repr(transparent)]` pure observation view providing
        // zero-copy reduction (compatible with both `Sized` and concrete/generic `?Sized` DSTs)
        // while isolating interior-mutable fields.
        #[allow(deprecated, non_camel_case_types)]
        unsafe impl #impl_generics #core_path::pure::view::HasView
            for #ident #ty_generics #where_clause
        {
            type View = #view_ident #ty_generics;

            #[inline]
            fn view(&self) -> &#view_ident #ty_generics {
                #[allow(clippy::ptr_as_ptr)]
                let __fy_ptr = ::core::ptr::from_ref(self) as *const #view_ident #ty_generics;
                // SAFETY: `#view_ident` is a `#[repr(transparent)]` wrapper with identical memory
                // layout to the host type (including fat-pointer metadata).
                unsafe { &*__fy_ptr }
            }
        }
    }
}
