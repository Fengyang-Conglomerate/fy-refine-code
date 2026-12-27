//! Expander for `#[derive(PureHash)]`: ignores `#[refine(opaque)]` fields and generates `BaseHash`
//! together with a consistent `Hash`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{DeriveInput, Fields, Ident, Index, Path, Result};

use crate::attr::{MemberAttrs, reject_packed_repr};
use crate::util::{
    GenericParamNames, SplitBounds, generics_for_view, impl_params_with_extra_types,
    merge_where_clause, resolve_view_ident, self_type_from_input,
};

use super::{SupportedData, collect_field_types, enum_variant_ignore_pat, parse_and_validate};

/// Expands `#[derive(PureHash)]`.
pub(crate) fn expand_pure_hash(input: &DeriveInput) -> Result<TokenStream> {
    reject_packed_repr(&input.attrs, "PureHash")?;
    let (attrs, data) = parse_and_validate(input, "PureHash")?;
    let core_path = attrs.core_path();
    let ident = &input.ident;
    let self_ty = self_type_from_input(input);
    let view_ident = resolve_view_ident(ident, attrs.view_ident.as_ref())?;

    let (impl_generics, ty_generics, orig_where) = input.generics.split_for_impl();
    let field_tys = collect_field_types(&data, &self_ty, orig_where, true)?;
    let generic_params = GenericParamNames::from_generics(&input.generics);
    let hash_bound = quote!(#core_path::pure::hash::PureHash);
    let split = SplitBounds::build(&field_tys, &generic_params, &hash_bound);
    let concrete_assert = split.concrete_assertion_block(&input.generics, &self_ty, &hash_bound);

    let std_where = merge_where_clause(orig_where, split.where_predicates.clone());
    let view_generics = generics_for_view(&input.generics, &self_ty);
    let c_param = generic_params.fresh_type_ident("__FyC");
    let h_param = generic_params.fresh_type_ident("__FyH");

    let base_impl_params = impl_params_with_extra_types(&view_generics, &[quote!(#c_param)]);
    let mut base_extra = vec![
        syn::parse_quote!(#c_param: ?::core::marker::Sized + #core_path::pure::ty::HasBase<Base = #view_ident #ty_generics>),
    ];
    base_extra.extend(split.where_predicates);
    let base_where = merge_where_clause(view_generics.where_clause.as_ref(), base_extra);
    let hash_body = gen_hash_body(ident, &data, &core_path, &c_param)?;

    Ok(quote! {
        // SAFETY: Deterministically delegates non-`opaque` fields to `PureHash::pure_hash`
        // (multi-variant enums hash their variant declaration index to stay stable across
        // cross-carrier monomorphizations) in strict congruence with `BaseEq` on the same base;
        // the `Hash` impl below delegates directly to this method so `Subset<P, T>: Borrow<T>`
        // writes identical hash byte sequences.
        #[allow(deprecated, non_camel_case_types, unreachable_code)]
        unsafe impl #base_impl_params
            #core_path::pure::hash::BaseHash<#c_param>
            for #view_ident #ty_generics
        #base_where
        {
            #[inline]
            fn hash<#h_param: ::core::hash::Hasher>(input: &#c_param, state: &mut #h_param) {
                let __fy_v: &#ident #ty_generics = &<Self as #core_path::pure::hash::BaseHash<
                    #c_param,
                >>::__fy_macro_hash_as_base(input)
                    .0;
                <Self as #core_path::pure::hash::BaseHash<
                    #c_param,
                >>::__fy_macro_hash_assert_owner_view::<#ident #ty_generics>();
                #hash_body
            }
        }

        #[allow(deprecated, non_camel_case_types)]
        impl #impl_generics ::core::hash::Hash for #ident #ty_generics #std_where {
            #[inline]
            fn hash<#h_param: ::core::hash::Hasher>(&self, state: &mut #h_param) {
                let __fy_v = <#view_ident #ty_generics as #core_path::pure::hash::BaseHash<
                    #view_ident #ty_generics,
                >>::__fy_macro_hash_view(self);
                <#view_ident #ty_generics as #core_path::pure::hash::BaseHash<
                    #view_ident #ty_generics,
                >>::hash(__fy_v, state);
            }
        }

        const _: () = {
            #concrete_assert
        };
    })
}

fn gen_hash_body(
    ident: &Ident,
    data: &SupportedData<'_>,
    core_path: &Path,
    c_param: &Ident,
) -> Result<TokenStream> {
    match data {
        SupportedData::Struct(ds) => gen_struct_hash_body(ds, core_path, c_param),
        SupportedData::Enum(de) => gen_enum_hash_body(ident, de, core_path, c_param),
    }
}

fn gen_struct_hash_body(
    ds: &syn::DataStruct,
    core_path: &Path,
    c_param: &Ident,
) -> Result<TokenStream> {
    let mut stmts = Vec::new();
    match &ds.fields {
        Fields::Named(named) => {
            for f in &named.named {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let f_ident = &f.ident;
                stmts.push(quote! {
                    <Self as #core_path::pure::hash::BaseHash<#c_param>>::__fy_macro_pure_hash(
                        &__fy_v.#f_ident,
                        state,
                    );
                });
            }
        }
        Fields::Unnamed(unnamed) => {
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    continue;
                }
                let idx = Index::from(i);
                stmts.push(quote! {
                    <Self as #core_path::pure::hash::BaseHash<#c_param>>::__fy_macro_pure_hash(
                        &__fy_v.#idx,
                        state,
                    );
                });
            }
        }
        Fields::Unit => {}
    }
    if stmts.is_empty() {
        Ok(quote!(let _ = (__fy_v, state);))
    } else {
        Ok(quote!(#(#stmts)*))
    }
}

fn gen_enum_hash_body(
    ident: &Ident,
    de: &syn::DataEnum,
    core_path: &Path,
    c_param: &Ident,
) -> Result<TokenStream> {
    if de.variants.is_empty() {
        return Ok(quote! {
            let _ = state;
            match *__fy_v {}
        });
    }
    let write_disc = de.variants.len() > 1;
    let mut arms = Vec::with_capacity(de.variants.len());
    for (idx, v) in de.variants.iter().enumerate() {
        let disc_stmt = if write_disc {
            quote!(::core::hash::Hash::hash(&#idx, state);)
        } else {
            TokenStream::new()
        };
        if MemberAttrs::parse(&v.attrs)?.opaque {
            let pat = enum_variant_ignore_pat(ident, v);
            let body = if write_disc {
                disc_stmt
            } else {
                quote!(let _ = state;)
            };
            arms.push(quote!(#pat => { #body }));
            continue;
        }
        arms.push(gen_enum_variant_hash_arm(
            ident, v, core_path, c_param, &disc_stmt,
        )?);
    }
    Ok(quote! {
        match __fy_v {
            #(#arms),*
        }
    })
}

fn gen_enum_variant_hash_arm(
    enum_ident: &Ident,
    v: &syn::Variant,
    core_path: &Path,
    c_param: &Ident,
    disc_stmt: &TokenStream,
) -> Result<TokenStream> {
    let v_ident = &v.ident;
    match &v.fields {
        Fields::Unit => {
            let body = if disc_stmt.is_empty() {
                quote!(let _ = state;)
            } else {
                disc_stmt.clone()
            };
            Ok(quote!(#enum_ident::#v_ident => { #body }))
        }
        Fields::Unnamed(unnamed) => {
            let mut pats = Vec::new();
            let mut stmts = Vec::new();
            if !disc_stmt.is_empty() {
                stmts.push(disc_stmt.clone());
            }
            for (i, f) in unnamed.unnamed.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    pats.push(quote!(_));
                } else {
                    let b = format_ident!("__fy_{i}");
                    pats.push(quote!(#b));
                    stmts.push(quote!(
                        <Self as #core_path::pure::hash::BaseHash<#c_param>>::__fy_macro_pure_hash(
                            #b,
                            state,
                        );
                    ));
                }
            }
            if stmts.is_empty() {
                stmts.push(quote!(let _ = state;));
            }
            Ok(quote!(#enum_ident::#v_ident(#(#pats),*) => { #(#stmts)* }))
        }
        Fields::Named(named) => {
            let mut pats = Vec::new();
            let mut stmts = Vec::new();
            if !disc_stmt.is_empty() {
                stmts.push(disc_stmt.clone());
            }
            let mut has_skipped = false;
            for (i, f) in named.named.iter().enumerate() {
                if MemberAttrs::parse(&f.attrs)?.opaque {
                    has_skipped = true;
                    continue;
                }
                let f_ident = &f.ident;
                let b = format_ident!("__fy_{i}");
                pats.push(quote!(#f_ident: #b));
                stmts.push(quote!(
                    <Self as #core_path::pure::hash::BaseHash<#c_param>>::__fy_macro_pure_hash(
                        #b,
                        state,
                    );
                ));
            }
            if stmts.is_empty() {
                stmts.push(quote!(let _ = state;));
            }
            let dots = if has_skipped {
                quote!(..)
            } else {
                TokenStream::new()
            };
            let comma = if !pats.is_empty() && has_skipped {
                quote!(,)
            } else {
                TokenStream::new()
            };
            Ok(quote!(#enum_ident::#v_ident { #(#pats),* #comma #dots } => { #(#stmts)* }))
        }
    }
}
