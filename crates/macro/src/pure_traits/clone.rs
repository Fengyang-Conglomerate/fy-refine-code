//! Expander for `#[derive(PureClone)]`: generates field-by-field `Clone` together with
//! `unsafe impl PureClone` (covering all fields, including `opaque` ones).

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DeriveInput, Fields, Ident, Index, Result};

use crate::attr::reject_packed_repr;
use crate::util::{GenericParamNames, SplitBounds, merge_where_clause, self_type_from_input};

use super::{SupportedData, collect_field_types, parse_and_validate};

/// Expands `#[derive(PureClone)]`.
pub(crate) fn expand_pure_clone(input: &DeriveInput) -> Result<TokenStream> {
    reject_packed_repr(&input.attrs, "PureClone")?;
    let (attrs, data) = parse_and_validate(input, "PureClone")?;
    let core_path = attrs.core_path();
    let ident = &input.ident;
    let self_ty = self_type_from_input(input);
    let (_, _, orig_where) = input.generics.split_for_impl();
    let field_tys = collect_field_types(&data, &self_ty, orig_where, false)?;
    let generic_params = GenericParamNames::from_generics(&input.generics);

    let clone_bound = quote!(::core::clone::Clone);
    let pure_clone_bound = quote!(#core_path::pure::ty::PureClone);
    let clone_split = SplitBounds::build(&field_tys, &generic_params, &clone_bound);
    let pure_split = SplitBounds::build(&field_tys, &generic_params, &pure_clone_bound);

    let concrete_assert =
        pure_split.concrete_assertion_block(&input.generics, &self_ty, &pure_clone_bound);
    let (impl_generics, ty_generics, orig_where) = input.generics.split_for_impl();
    let clone_where = merge_where_clause(orig_where, clone_split.where_predicates);
    let pure_where = merge_where_clause(orig_where, pure_split.where_predicates);
    let clone_body = gen_clone_body(&data);

    Ok(quote! {
        #[allow(clippy::expl_impl_clone_on_copy, deprecated, non_camel_case_types, unreachable_code)]
        impl #impl_generics ::core::clone::Clone for #ident #ty_generics #clone_where {
            #[inline]
            fn clone(&self) -> Self {
                #clone_body
            }
        }

        // SAFETY: `Clone` is generated field-by-field by this macro and every field implements
        // `PureClone`, while the `PureClone: PureDrop` supertrait statically requires the
        // container itself to implement `PureDrop`, guaranteeing that both `clone` and `clone_from`
        // old-value drops terminate without side effects and preserve pure observation semantics.
        #[allow(deprecated, non_camel_case_types)]
        unsafe impl #impl_generics #core_path::pure::ty::PureClone
            for #ident #ty_generics #pure_where
        {}

        const _: () = {
            #concrete_assert
        };
    })
}

fn gen_clone_body(data: &SupportedData<'_>) -> TokenStream {
    match data {
        SupportedData::Struct(ds) => match &ds.fields {
            Fields::Named(named) => {
                let inits = named.named.iter().map(|f| {
                    let f_ident = &f.ident;
                    quote!(#f_ident: ::core::clone::Clone::clone(&self.#f_ident))
                });
                quote!(Self { #(#inits),* })
            }
            Fields::Unnamed(unnamed) => {
                let inits = (0..unnamed.unnamed.len()).map(|i| {
                    let idx = Index::from(i);
                    quote!(::core::clone::Clone::clone(&self.#idx))
                });
                quote!(Self(#(#inits),*))
            }
            Fields::Unit => quote!(Self),
        },
        SupportedData::Enum(de) => {
            if de.variants.is_empty() {
                quote!(match *self {})
            } else {
                let arms = de.variants.iter().map(|v| {
                    let v_ident = &v.ident;
                    match &v.fields {
                        Fields::Unit => quote!(Self::#v_ident => Self::#v_ident),
                        Fields::Unnamed(unnamed) => {
                            let binds: Vec<Ident> = (0..unnamed.unnamed.len())
                                .map(|i| format_ident!("__fy_{i}"))
                                .collect();
                            let clones = binds
                                .iter()
                                .map(|b| quote!(::core::clone::Clone::clone(#b)));
                            quote!(Self::#v_ident(#(#binds),*) => Self::#v_ident(#(#clones),*))
                        }
                        Fields::Named(named) => {
                            let mut pats = Vec::with_capacity(named.named.len());
                            let mut clones = Vec::with_capacity(named.named.len());
                            for (i, f) in named.named.iter().enumerate() {
                                let f_ident = &f.ident;
                                let bind = format_ident!("__fy_{i}");
                                pats.push(quote!(#f_ident: #bind));
                                clones.push(quote!(#f_ident: ::core::clone::Clone::clone(#bind)));
                            }
                            quote!(Self::#v_ident { #(#pats),* } => Self::#v_ident { #(#clones),* })
                        }
                    }
                });
                quote!(match self { #(#arms),* })
            }
        }
    }
}
