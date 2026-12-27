//! Shared procedural macro utilities: identifier case conversion, visibility intersection and
//! child-module path adaptation, recursive `Self` substitution, generic parameter
//! (type/`const`/lifetime) usage detection, Peano slot-type construction, and `trivial_bounds`-free
//! bound assembly.

use std::collections::{HashMap, HashSet};

use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{format_ident, quote};
use syn::visit::{self, Visit};
use syn::visit_mut::{self, VisitMut};
use syn::{
    DeriveInput, Error, Expr, GenericParam, Generics, Ident, Path, QSelf, Result, Type, Visibility,
    WhereClause, WherePredicate,
};

/// Rust reserved keywords (escaped as `r#...` when colliding with generated module/operator names).
const RUST_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while", "abstract", "become", "box", "do", "final", "macro",
    "override", "priv", "try", "typeof", "unsized", "virtual", "yield", "gen",
];

/// Keywords that cannot be written with a `r#` raw identifier prefix.
const NON_RAW_KEYWORDS: &[&str] = &["self", "Self", "super", "crate"];

/// Strips the `r#` raw identifier prefix to obtain the canonical logical name (used for collision
/// checks so `r#Enum` cannot bypass deduplication).
pub(crate) fn strip_raw_ident(ident: &Ident) -> String {
    let raw = ident.to_string();
    raw.strip_prefix("r#").unwrap_or(&raw).to_owned()
}

/// Converts an `UpperCamelCase` or mixed identifier into a valid `snake_case` identifier (for
/// default module names).
pub(crate) fn to_snake_case_ident(ident: &Ident) -> Ident {
    let stripped = strip_raw_ident(ident);
    let chars: Vec<char> = stripped.chars().collect();
    let mut out = String::with_capacity(stripped.len().saturating_add(4));

    for (idx, &ch) in chars.iter().enumerate() {
        if ch.is_uppercase() {
            if let Some(prev_idx) = idx.checked_sub(1) {
                let prev = chars[prev_idx];
                let next_is_lower = idx
                    .checked_add(1)
                    .and_then(|next_idx| chars.get(next_idx))
                    .is_some_and(|c| c.is_lowercase());
                if prev != '_' && (prev.is_lowercase() || prev.is_ascii_digit() || next_is_lower) {
                    out.push('_');
                }
            }
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        } else {
            out.push(ch);
        }
    }

    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert_str(0, "mod_");
    }

    make_ident_safe(&out, ident.span(), "_mod")
}

/// Converts a `snake_case` field name into an `UpperCamelCase` identifier (for field projection
/// operator names).
///
/// Valid field names such as `_0` or `_1st` that begin with a digit after stripping underscores
/// are automatically prefixed with `Field` (e.g., `Field0`, `Field1st`) so `Ident::new` never
/// panics inside the proc macro.
pub(crate) fn to_upper_camel_ident(ident: &Ident) -> Ident {
    let stripped = strip_raw_ident(ident);
    let mut out = String::with_capacity(stripped.len());
    let mut upper_next = true;

    for ch in stripped.chars() {
        if ch == '_' {
            upper_next = true;
        } else if upper_next {
            for uc in ch.to_uppercase() {
                out.push(uc);
            }
            upper_next = false;
        } else {
            out.push(ch);
        }
    }

    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert_str(0, "Field");
    }

    make_ident_safe(&out, ident.span(), "Field")
}

/// Builds a keyword-safe identifier: regular keywords use `r#`, while non-raw keywords receive a
/// fallback suffix.
fn make_ident_safe(name: &str, span: Span, fallback_suffix: &str) -> Ident {
    if NON_RAW_KEYWORDS.contains(&name) {
        Ident::new(&format!("{name}{fallback_suffix}"), span)
    } else if RUST_KEYWORDS.contains(&name) {
        Ident::new_raw(name, span)
    } else {
        Ident::new(name, span)
    }
}

/// Resolves and validates the generated transparent view struct name, statically rejecting
/// collisions with the host container.
pub(crate) fn resolve_view_ident(
    container_ident: &Ident,
    explicit_view: Option<&Ident>,
) -> Result<Ident> {
    let view_ident = explicit_view
        .cloned()
        .unwrap_or_else(|| default_view_ident(container_ident));
    if strip_raw_ident(&view_ident) == strip_raw_ident(container_ident) {
        return Err(Error::new(
            explicit_view.map_or_else(|| container_ident.span(), Ident::span),
            format!(
                "generated view `{view_ident}` collides with type `{container_ident}`; specify a distinct name via `#[refine(view = ...)]`"
            ),
        ));
    }
    Ok(view_ident)
}

/// Resolves the generated child module name, statically rejecting collisions with the host
/// container or transparent view (e.g., lowercase types like `struct sockaddr_in` or colliding
/// `#[refine(view = ...)]`).
pub(crate) fn resolve_module_ident(
    container_ident: &Ident,
    view_ident: &Ident,
    explicit_mod: Option<&Ident>,
) -> Result<Ident> {
    let mod_ident = explicit_mod
        .cloned()
        .unwrap_or_else(|| to_snake_case_ident(container_ident));
    let mod_key = strip_raw_ident(&mod_ident);
    if mod_key == strip_raw_ident(container_ident) {
        return Err(Error::new(
            explicit_mod.map_or_else(|| container_ident.span(), Ident::span),
            format!(
                "generated module `{mod_ident}` collides with type `{container_ident}`; specify a distinct name via `#[refine(module = ...)]`"
            ),
        ));
    }
    if mod_key == strip_raw_ident(view_ident) {
        return Err(Error::new(
            explicit_mod.map_or_else(|| view_ident.span(), Ident::span),
            format!(
                "generated module `{mod_ident}` collides with view `{view_ident}`; specify distinct names via `#[refine(module = ...)]` or `#[refine(view = ...)]`"
            ),
        ));
    }
    Ok(mod_ident)
}

/// Computes the effective visibility intersection of a container and its field: private fields
/// never leak publicly when the container is `pub`, and field visibility never exceeds the
/// container's own visibility.
pub(crate) fn effective_field_vis(
    container_vis: &Visibility,
    field_vis: &Visibility,
) -> Visibility {
    match (container_vis, field_vis) {
        (Visibility::Inherited, _) | (_, Visibility::Inherited) => Visibility::Inherited,
        (_, Visibility::Public(_)) => container_vis.clone(),
        (Visibility::Public(_), Visibility::Restricted(r)) => {
            if r.path.is_ident("self") {
                Visibility::Inherited
            } else {
                field_vis.clone()
            }
        }
        (Visibility::Restricted(cr), Visibility::Restricted(fr)) => {
            if fr.path.is_ident("self") || cr.path.is_ident("self") {
                Visibility::Inherited
            } else if fr.path.is_ident("crate") {
                container_vis.clone()
            } else if cr.path.is_ident("crate") {
                field_vis.clone()
            } else if let Some(order) = compare_restricted_paths(&cr.path, &fr.path) {
                match order {
                    core::cmp::Ordering::Less | core::cmp::Ordering::Equal => container_vis.clone(),
                    core::cmp::Ordering::Greater => field_vis.clone(),
                }
            } else {
                // The two paths diverge or cannot be ordered syntactically; conservatively narrow
                // to module-private so visibility never widens past the container.
                Visibility::Inherited
            }
        }
    }
}

/// Returns whether a tuple struct field is at least as visible as its container (preventing
/// global `Proj<I>` operators from leaking private tuple slots).
pub(crate) fn is_tuple_field_vis_exposed(
    container_vis: &Visibility,
    field_vis: &Visibility,
) -> bool {
    match (container_vis, field_vis) {
        (Visibility::Inherited, _) | (_, Visibility::Public(_)) => true,
        (Visibility::Public(_), _) => false,
        (Visibility::Restricted(cr), Visibility::Inherited) => cr.path.is_ident("self"),
        (Visibility::Restricted(cr), Visibility::Restricted(fr)) => {
            if cr.path.is_ident("self") || fr.path.is_ident("crate") {
                true
            } else if fr.path.is_ident("self") || cr.path.is_ident("crate") {
                false
            } else if let Some(order) = compare_restricted_paths(&cr.path, &fr.path) {
                // `order <= Equal` means `container` is narrower than or equal to `field` (i.e.,
                // the field is at least as visible as the container).
                matches!(
                    order,
                    core::cmp::Ordering::Less | core::cmp::Ordering::Equal
                )
            } else {
                paths_ident_equal(&cr.path, &fr.path)
            }
        }
    }
}

/// Compares the relative scope of two restricted visibility paths (`Less` means `a` is strictly
/// narrower than `b`, `Greater` means `a` is strictly wider than `b`, and `None` means
/// syntactically incomparable or diverging).
fn compare_restricted_paths(a: &Path, b: &Path) -> Option<core::cmp::Ordering> {
    if paths_ident_equal(a, b) {
        return Some(core::cmp::Ordering::Equal);
    }
    if is_pure_super_chain(a) && is_pure_super_chain(b) {
        // Shorter `super` chains denote narrower scopes (`pub(super)` is narrower than
        // `pub(in super::super)`).
        return Some(a.segments.len().cmp(&b.segments.len()));
    }
    if is_crate_rooted_path(a) && is_crate_rooted_path(b) {
        // `crate::a::b` is deeper than `crate::a` and therefore has a narrower scope.
        if path_is_prefix(a, b) {
            return Some(core::cmp::Ordering::Greater);
        }
        if path_is_prefix(b, a) {
            return Some(core::cmp::Ordering::Less);
        }
    }
    None
}

fn is_pure_super_chain(p: &Path) -> bool {
    p.leading_colon.is_none()
        && !p.segments.is_empty()
        && p.segments.iter().all(|s| s.ident == "super")
}

fn is_crate_rooted_path(p: &Path) -> bool {
    p.leading_colon.is_none() && p.segments.first().is_some_and(|s| s.ident == "crate")
}

fn path_is_prefix(prefix: &Path, full: &Path) -> bool {
    prefix.segments.len() <= full.segments.len()
        && prefix
            .segments
            .iter()
            .zip(full.segments.iter())
            .all(|(x, y)| strip_raw_ident(&x.ident) == strip_raw_ident(&y.ident))
}

fn paths_ident_equal(a: &Path, b: &Path) -> bool {
    a.leading_colon.is_some() == b.leading_colon.is_some()
        && a.segments.len() == b.segments.len()
        && a.segments
            .iter()
            .zip(b.segments.iter())
            .all(|(x, y)| strip_raw_ident(&x.ident) == strip_raw_ident(&y.ident))
}

/// Computes the exact visibility corresponding to an outer type's visibility **inside a direct
/// child module**, ensuring items generated inside child modules for private or `pub(super)` types
/// never trigger `unreachable_pub` warnings.
pub(crate) fn child_module_vis(parent_vis: &Visibility) -> Visibility {
    match parent_vis {
        Visibility::Public(_) => parent_vis.clone(),
        Visibility::Inherited => syn::parse_quote!(pub(super)),
        Visibility::Restricted(restricted) => {
            let path = &restricted.path;
            if path.is_ident("crate") || path.leading_colon.is_some() {
                parent_vis.clone()
            } else if path.is_ident("self") {
                syn::parse_quote!(pub(super))
            } else if let Some(first) = path.segments.first() {
                if first.ident == "crate" {
                    parent_vis.clone()
                } else if first.ident == "self" {
                    let rest: Vec<_> = path.segments.iter().skip(1).collect();
                    syn::parse_quote!(pub(in super #(::#rest)*))
                } else {
                    syn::parse_quote!(pub(in super::#path))
                }
            } else {
                syn::parse_quote!(pub(super))
            }
        }
    }
}

/// Shifts visibility one additional level inward into a grandchild module (used for second-level
/// field projection modules of named-variant payload views).
pub(crate) fn grandchild_module_vis(parent_vis: &Visibility) -> Visibility {
    let level1 = child_module_vis(parent_vis);
    child_module_vis(&level1)
}

/// Default view struct name: `<Name>View`.
pub(crate) fn default_view_ident(ty_ident: &Ident) -> Ident {
    format_ident!("{ty_ident}View", span = ty_ident.span())
}

/// Builds the concrete syntax for the target container type (`#ident #ty_generics`) for recursive
/// `Self` substitution.
pub(crate) fn self_type_from_input(input: &DeriveInput) -> Type {
    let ident = &input.ident;
    let (_, ty_generics, _) = input.generics.split_for_impl();
    syn::parse_quote!(#ident #ty_generics)
}

/// Recursively substitutes `Self` (including `Self::Assoc` and const expressions such as
/// `[T; Self::CONST]` / `[T; { len_for::<Self>() }]`) with the concrete container type `self_ty`,
/// avoiding `E0411` / `E0599` / `E0308` inside separate view `impl` blocks or free assertion
/// functions.
pub(crate) fn replace_self_in_type_with_where(
    ty: &Type,
    self_ty: &Type,
    where_clause: Option<&WhereClause>,
) -> Type {
    let unique_self_trait = extract_unique_self_trait_bound(where_clause, self_ty);
    let mut cloned = ty.clone();
    let mut replacer = SelfTypeReplacer {
        self_ty,
        unique_self_trait: unique_self_trait.as_ref(),
        depth: 0,
    };
    replacer.visit_type_mut(&mut cloned);
    cloned
}

/// Returns a copy of `Generics` with default arguments stripped and all `Self` occurrences in
/// inline generic bounds and `where` clauses replaced by `self_ty` (used for transparent view
/// struct declarations, `for #view_ident` impls, and free static assertion functions).
pub(crate) fn generics_for_view(generics: &Generics, self_ty: &Type) -> Generics {
    let mut stripped = generics_without_defaults(generics);
    let unique_self_trait =
        extract_unique_self_trait_bound(generics.where_clause.as_ref(), self_ty);
    let mut replacer = SelfTypeReplacer {
        self_ty,
        unique_self_trait: unique_self_trait.as_ref(),
        depth: 0,
    };
    for param in &mut stripped.params {
        match param {
            GenericParam::Type(tp) => {
                for bound in &mut tp.bounds {
                    replacer.visit_type_param_bound_mut(bound);
                }
            }
            GenericParam::Const(cp) => {
                replacer.visit_type_mut(&mut cp.ty);
            }
            GenericParam::Lifetime(_) => {}
        }
    }
    if let Some(wc) = &mut stripped.where_clause {
        replacer.visit_where_clause_mut(wc);
    }
    stripped
}

/// Returns whether position `idx` in a token sequence is immediately followed by `::`.
fn is_followed_by_path_sep(tokens: &[TokenTree], idx: usize) -> bool {
    matches!(
        (
            idx.checked_add(1).and_then(|i| tokens.get(i)),
            idx.checked_add(2).and_then(|i| tokens.get(i)),
        ),
        (Some(TokenTree::Punct(p1)), Some(TokenTree::Punct(p2)))
            if p1.as_char() == ':'
                && p1.spacing() == proc_macro2::Spacing::Joint
                && p2.as_char() == ':'
    )
}

/// Detects whether a path contains an associated-item reference of the form `Self::...`
/// (preventing self-referential cycles from bounds like `where Self: Trait<Self::Other>`).
pub(crate) fn path_contains_self_assoc(path: &Path) -> bool {
    struct SelfAssocFinder(bool);
    impl SelfAssocFinder {
        fn scan_tokens(&mut self, ts: TokenStream) {
            let tokens: Vec<TokenTree> = ts.into_iter().collect();
            for (idx, tt) in tokens.iter().enumerate() {
                if self.0 {
                    return;
                }
                match tt {
                    TokenTree::Ident(id) if id == "Self" => {
                        let preceded_by_colon =
                            idx.checked_sub(1).and_then(|i| tokens.get(i)).is_some_and(
                                |t| matches!(t, TokenTree::Punct(p) if p.as_char() == ':'),
                            );
                        if !preceded_by_colon && is_followed_by_path_sep(&tokens, idx) {
                            self.0 = true;
                            return;
                        }
                    }
                    TokenTree::Group(g) => self.scan_tokens(g.stream()),
                    _ => {}
                }
            }
        }
    }
    impl<'ast> Visit<'ast> for SelfAssocFinder {
        fn visit_expr(&mut self, node: &'ast Expr) {
            if self.0 {
                return;
            }
            if let Expr::Verbatim(ts) = node {
                self.scan_tokens(ts.clone());
                return;
            }
            visit::visit_expr(self, node);
        }

        fn visit_macro(&mut self, node: &'ast syn::Macro) {
            if self.0 {
                return;
            }
            self.scan_tokens(node.tokens.clone());
            visit::visit_macro(self, node);
        }

        fn visit_type_path(&mut self, node: &'ast syn::TypePath) {
            if self.0 {
                return;
            }
            if node.qself.is_none()
                && node.path.leading_colon.is_none()
                && node.path.segments.len() > 1
                && node
                    .path
                    .segments
                    .first()
                    .is_some_and(|seg| seg.ident == "Self")
            {
                self.0 = true;
                return;
            }
            visit::visit_type_path(self, node);
        }

        fn visit_expr_path(&mut self, node: &'ast syn::ExprPath) {
            if self.0 {
                return;
            }
            if node.qself.is_none()
                && node.path.leading_colon.is_none()
                && node.path.segments.len() > 1
                && node
                    .path
                    .segments
                    .first()
                    .is_some_and(|seg| seg.ident == "Self")
            {
                self.0 = true;
                return;
            }
            visit::visit_expr_path(self, node);
        }
    }
    let mut finder = SelfAssocFinder(false);
    finder.visit_path(path);
    finder.0
}

/// Strips associated-type and associated-const equality bindings from a trait path (e.g.,
/// `Trait<T, Item = u8>` -> `Trait<T>`) so it can be embedded in a fully qualified path
/// `<SelfTy as Trait<T>>::Assoc`.
fn strip_assoc_bindings_from_trait_path(path: &mut Path) {
    for seg in &mut path.segments {
        if let syn::PathArguments::AngleBracketed(ab) = &mut seg.arguments {
            let kept: syn::punctuated::Punctuated<syn::GenericArgument, syn::token::Comma> = ab
                .args
                .iter()
                .filter(|arg| {
                    !matches!(
                        arg,
                        syn::GenericArgument::AssocType(_)
                            | syn::GenericArgument::AssocConst(_)
                            | syn::GenericArgument::Constraint(_)
                    )
                })
                .cloned()
                .collect();
            if kept.is_empty() {
                seg.arguments = syn::PathArguments::None;
            } else {
                ab.args = kept;
            }
        }
    }
}

/// If the `where` clause contains a unique non-standard, non-marker trait bound on `Self` (such as
/// `Self: HasItem`), cleans its associated bindings and embedded `Self` references and returns the
/// trait path to disambiguate unqualified `Self::Assoc` and `Self::CONST`.
fn extract_unique_self_trait_bound(
    where_clause: Option<&WhereClause>,
    self_ty: &Type,
) -> Option<Path> {
    const IGNORED_TRAITS: &[&str] = &[
        "Sized",
        "Send",
        "Sync",
        "Unpin",
        "Copy",
        "Clone",
        "Debug",
        "Default",
        "PartialEq",
        "Eq",
        "PartialOrd",
        "Ord",
        "Hash",
        "Drop",
        "PureDrop",
        "PureClone",
        "PureEq",
        "PureOrd",
        "PureHash",
        "HasView",
        "IsBase",
        "HasBase",
    ];
    let wc = where_clause?;
    let mut found: Option<Path> = None;
    for pred in &wc.predicates {
        if let WherePredicate::Type(pt) = pred
            && pt.lifetimes.is_none()
            && let Type::Path(tp) = &pt.bounded_ty
            && tp.qself.is_none()
            && tp.path.is_ident("Self")
        {
            for bound in &pt.bounds {
                if let syn::TypeParamBound::Trait(tb) = bound {
                    if tb.lifetimes.is_some() {
                        continue;
                    }
                    let last = tb.path.segments.last().map(|s| strip_raw_ident(&s.ident));
                    if last
                        .as_deref()
                        .is_some_and(|name| IGNORED_TRAITS.contains(&name))
                    {
                        continue;
                    }
                    if found.is_some() {
                        return None;
                    }
                    let mut cleaned = tb.path.clone();
                    strip_assoc_bindings_from_trait_path(&mut cleaned);
                    if path_contains_self_assoc(&cleaned) {
                        return None;
                    }
                    let mut sanitize = SelfTypeReplacer {
                        self_ty,
                        unique_self_trait: None,
                        depth: 0,
                    };
                    sanitize.visit_path_mut(&mut cleaned);
                    found = Some(cleaned);
                }
            }
        }
    }
    found
}

const MAX_SELF_REPLACE_DEPTH: usize = 64;

struct SelfTypeReplacer<'a> {
    self_ty: &'a Type,
    unique_self_trait: Option<&'a Path>,
    depth: usize,
}

impl SelfTypeReplacer<'_> {
    fn replace_self_tokens(&self, ts: TokenStream) -> TokenStream {
        let self_ty = self.self_ty;
        let tokens: Vec<TokenTree> = ts.into_iter().collect();
        let mut out = Vec::with_capacity(tokens.len());
        for (idx, tt) in tokens.iter().enumerate() {
            match tt {
                TokenTree::Ident(id) if id == "Self" => {
                    if is_followed_by_path_sep(&tokens, idx) {
                        if let Some(trait_path) = self.unique_self_trait {
                            out.extend(quote!(<#self_ty as #trait_path>));
                        } else {
                            out.extend(quote!(<#self_ty>));
                        }
                    } else {
                        out.extend(quote!(#self_ty));
                    }
                }
                TokenTree::Group(g) => {
                    let inner = self.replace_self_tokens(g.stream());
                    let mut ng = proc_macro2::Group::new(g.delimiter(), inner);
                    ng.set_span(g.span());
                    out.push(TokenTree::Group(ng));
                }
                other => out.push(other.clone()),
            }
        }
        out.into_iter().collect()
    }
}

impl VisitMut for SelfTypeReplacer<'_> {
    fn visit_type_mut(&mut self, node: &mut Type) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        if let Type::Verbatim(ts) = node {
            *ts = self.replace_self_tokens(core::mem::take(ts));
            return;
        }
        if let Type::Path(tp) = node
            && tp.qself.is_none()
            && tp.path.leading_colon.is_none()
            && tp
                .path
                .segments
                .first()
                .is_some_and(|seg| seg.ident == "Self")
        {
            if tp.path.segments.len() == 1 {
                *node = self.self_ty.clone();
                return;
            }
            let mut rest: Vec<_> = tp.path.segments.iter().skip(1).cloned().collect();
            self.depth = self.depth.saturating_add(1);
            for seg in &mut rest {
                visit_mut::visit_path_segment_mut(self, seg);
            }
            self.depth = self.depth.saturating_sub(1);
            if let Some(trait_path) = self.unique_self_trait {
                let self_ty = self.self_ty;
                *node = syn::parse_quote!(<#self_ty as #trait_path>::#(#rest)::*);
                return;
            }
            let mut rest_segments = syn::punctuated::Punctuated::new();
            for seg in rest {
                rest_segments.push(seg);
            }
            tp.qself = Some(QSelf {
                lt_token: syn::token::Lt::default(),
                ty: Box::new(self.self_ty.clone()),
                position: 0,
                as_token: None,
                gt_token: syn::token::Gt::default(),
            });
            tp.path.leading_colon = Some(syn::token::PathSep::default());
            tp.path.segments = rest_segments;
            return;
        }
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_type_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }

    fn visit_macro_mut(&mut self, node: &mut syn::Macro) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        node.tokens = self.replace_self_tokens(core::mem::take(&mut node.tokens));
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_macro_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }

    fn visit_expr_mut(&mut self, node: &mut Expr) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        if let Expr::Verbatim(ts) = node {
            *ts = self.replace_self_tokens(core::mem::take(ts));
            return;
        }
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_expr_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }

    fn visit_expr_path_mut(&mut self, node: &mut syn::ExprPath) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        if node.qself.is_none()
            && node.path.leading_colon.is_none()
            && node.path.segments.len() > 1
            && node
                .path
                .segments
                .first()
                .is_some_and(|seg| seg.ident == "Self")
        {
            let mut rest: Vec<_> = node.path.segments.iter().skip(1).cloned().collect();
            self.depth = self.depth.saturating_add(1);
            for seg in &mut rest {
                visit_mut::visit_path_segment_mut(self, seg);
            }
            self.depth = self.depth.saturating_sub(1);
            if let Some(trait_path) = self.unique_self_trait {
                let self_ty = self.self_ty;
                *node = syn::parse_quote!(<#self_ty as #trait_path>::#(#rest)::*);
                return;
            }
            let mut rest_segments = syn::punctuated::Punctuated::new();
            for seg in rest {
                rest_segments.push(seg);
            }
            node.qself = Some(QSelf {
                lt_token: syn::token::Lt::default(),
                ty: Box::new(self.self_ty.clone()),
                position: 0,
                as_token: None,
                gt_token: syn::token::Gt::default(),
            });
            node.path.leading_colon = Some(syn::token::PathSep::default());
            node.path.segments = rest_segments;
            return;
        }
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_expr_path_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }
}

/// Generates the type-level Peano slot index `Zero` / `Next<Zero>` / ... .
pub(crate) fn peano_index(core_path: &Path, index: usize) -> TokenStream {
    let mut ts = quote!(#core_path::pure::variant::Zero);
    for _ in 0..index {
        ts = quote!(#core_path::pure::variant::Next<#ts>);
    }
    ts
}

/// Set of all parameter names declared in a `Generics` block (covering type, `const`, and lifetime
/// parameters).
pub(crate) struct GenericParamNames {
    types: HashSet<String>,
    consts: HashSet<String>,
    lifetimes: HashSet<String>,
}

impl GenericParamNames {
    /// Extracts all type, `const`, and lifetime parameter names from `Generics` (stripping `r#`
    /// raw prefixes so `r#T` matches `T`).
    pub(crate) fn from_generics(generics: &Generics) -> Self {
        let types = generics
            .type_params()
            .map(|tp| strip_raw_ident(&tp.ident))
            .collect();
        let consts = generics
            .const_params()
            .map(|cp| strip_raw_ident(&cp.ident))
            .collect();
        let lifetimes = generics
            .lifetimes()
            .map(|lp| strip_raw_ident(&lp.lifetime.ident))
            .collect();
        Self {
            types,
            consts,
            lifetimes,
        }
    }

    /// Generates an internal macro lifetime that does not collide with any existing lifetime
    /// parameter on the container (e.g., `'__fy_a` / `'__fy_a_1`).
    pub(crate) fn fresh_lifetime(&self, base: &str) -> syn::Lifetime {
        let mut candidate = base.to_owned();
        let mut suffix: usize = 1;
        while self.lifetimes.contains(&candidate) {
            candidate = format!("{base}_{suffix}");
            suffix = suffix.saturating_add(1);
        }
        syn::Lifetime::new(&format!("'{candidate}"), Span::call_site())
    }

    /// Generates an internal macro type parameter name that does not collide with any existing
    /// type or `const` parameter on the container (e.g., `__FyL` / `__FyL_1`).
    pub(crate) fn fresh_type_ident(&self, base: &str) -> Ident {
        let mut candidate = base.to_owned();
        let mut suffix: usize = 1;
        while self.types.contains(&candidate) || self.consts.contains(&candidate) {
            candidate = format!("{base}_{suffix}");
            suffix = suffix.saturating_add(1);
        }
        Ident::new(&candidate, Span::call_site())
    }
}

struct ParamFinder<'a> {
    params: &'a GenericParamNames,
    found: bool,
}

impl ParamFinder<'_> {
    fn scan_token_stream(&mut self, ts: TokenStream) {
        let mut prev_apostrophe = false;
        for tt in ts {
            if self.found {
                return;
            }
            match tt {
                TokenTree::Punct(p) if p.as_char() == '\'' => {
                    prev_apostrophe = true;
                }
                TokenTree::Ident(id) => {
                    let name = strip_raw_ident(&id);
                    if prev_apostrophe {
                        prev_apostrophe = false;
                    } else if self.params.types.contains(&name)
                        || self.params.consts.contains(&name)
                    {
                        self.found = true;
                        return;
                    }
                }
                TokenTree::Group(g) => {
                    prev_apostrophe = false;
                    self.scan_token_stream(g.stream());
                }
                _ => {
                    prev_apostrophe = false;
                }
            }
        }
    }
}

impl<'ast> Visit<'ast> for ParamFinder<'_> {
    fn visit_type(&mut self, node: &'ast Type) {
        if self.found {
            return;
        }
        if let Type::Verbatim(ts) = node {
            self.scan_token_stream(ts.clone());
            return;
        }
        visit::visit_type(self, node);
    }

    fn visit_expr(&mut self, node: &'ast Expr) {
        if self.found {
            return;
        }
        if let Expr::Verbatim(ts) = node {
            self.scan_token_stream(ts.clone());
            return;
        }
        visit::visit_expr(self, node);
    }

    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        if self.found {
            return;
        }
        self.scan_token_stream(node.tokens.clone());
        visit::visit_macro(self, node);
    }

    fn visit_type_path(&mut self, node: &'ast syn::TypePath) {
        if self.found {
            return;
        }
        if node.qself.is_none()
            && node.path.leading_colon.is_none()
            && let Some(first) = node.path.segments.first()
        {
            let name = strip_raw_ident(&first.ident);
            // Note: `syn` also parses bare `const` generic names in type-argument position
            // (e.g., `Foo<N>`) as single-segment `TypePath`s.
            let matched = if node.path.segments.len() == 1 {
                self.params.types.contains(&name) || self.params.consts.contains(&name)
            } else {
                self.params.types.contains(&name)
            };
            if matched {
                self.found = true;
                return;
            }
        }
        visit::visit_type_path(self, node);
    }

    fn visit_expr_path(&mut self, node: &'ast syn::ExprPath) {
        if self.found {
            return;
        }
        if node.qself.is_none()
            && node.path.leading_colon.is_none()
            && let Some(first) = node.path.segments.first()
        {
            let name = strip_raw_ident(&first.ident);
            let matched = if node.path.segments.len() == 1 {
                self.params.consts.contains(&name)
            } else {
                self.params.types.contains(&name)
            };
            if matched {
                self.found = true;
                return;
            }
        }
        visit::visit_expr_path(self, node);
    }
}

/// Checks whether `ty` directly or indirectly mentions any type or `const` generic parameter of
/// the container (including raw identifiers `r#T`, macro invocations `Type::Macro`, and `{ N }`
/// const blocks).
///
/// Concrete types referencing only container lifetime parameters (such as `Cell<&'a u8>` or
/// `&'a str`) return `false`, ensuring trait bounds are checked immediately at the derive site
/// rather than deferred to downstream callers.
pub(crate) fn type_mentions_type_or_const_param(ty: &Type, params: &GenericParamNames) -> bool {
    let mut finder = ParamFinder {
        params,
        found: false,
    };
    finder.visit_type(ty);
    finder.found
}

/// Returns a copy of `Generics` with default arguments removed (reused by `impl<...>` headers and
/// transparent view wrapper definitions).
pub(crate) fn generics_without_defaults(generics: &Generics) -> Generics {
    let mut stripped = generics.clone();
    for param in &mut stripped.params {
        match param {
            GenericParam::Type(tp) => {
                tp.default = None;
            }
            GenericParam::Const(cp) => {
                cp.default = None;
            }
            GenericParam::Lifetime(_) => {}
        }
    }
    stripped
}

/// Safely merges additional `where` predicates into an existing `Option<&WhereClause>`.
pub(crate) fn merge_where_clause(
    base: Option<&WhereClause>,
    extra: Vec<WherePredicate>,
) -> Option<WhereClause> {
    let mut predicates: Vec<WherePredicate> =
        base.map_or_else(Vec::new, |wc| wc.predicates.iter().cloned().collect());
    predicates.extend(extra);
    if predicates.is_empty() {
        None
    } else {
        Some(syn::parse_quote!(where #(#predicates),*))
    }
}

/// Partitions field bounds into generic `where` predicates and zero-cost concrete static
/// assertions, eliminating `trivial_bounds` warnings on non-generic types while preserving strict
/// compile-time checking.
pub(crate) struct SplitBounds {
    /// Generic bounds to append to the `impl` header's `where` clause.
    pub(crate) where_predicates: Vec<WherePredicate>,
    /// Concrete bound-check statements to place inside a static assertion function.
    pub(crate) concrete_checks: Vec<TokenStream>,
}

impl SplitBounds {
    /// Applies `bound_tokens` to every type in `types` and partitions each into generic vs.
    /// concrete checks.
    pub(crate) fn build(
        types: &[Type],
        params: &GenericParamNames,
        bound_tokens: &TokenStream,
    ) -> Self {
        let mut where_predicates = Vec::new();
        let mut concrete_checks = Vec::new();

        for ty in types {
            if type_mentions_type_or_const_param(ty, params) {
                let pred: WherePredicate = syn::parse_quote!(#ty: #bound_tokens);
                where_predicates.push(pred);
            } else {
                concrete_checks.push(quote! {
                    __fy_assert_bound::<#ty>();
                });
            }
        }

        Self {
            where_predicates,
            concrete_checks,
        }
    }

    /// If concrete checks are present, emits a zero-cost compile-time assertion function suitable
    /// for a `const _: ()` block (automatically substituting `Self` in inline bounds and `where`
    /// clauses).
    pub(crate) fn concrete_assertion_block(
        &self,
        generics: &Generics,
        self_ty: &Type,
        bound_tokens: &TokenStream,
    ) -> TokenStream {
        if self.concrete_checks.is_empty() {
            return TokenStream::new();
        }
        let resolved_generics = generics_for_view(generics, self_ty);
        let (impl_generics, _, resolved_where) = resolved_generics.split_for_impl();
        let params = GenericParamNames::from_generics(generics);
        let check_ident = params.fresh_type_ident("__FyCheck");
        let checks = &self.concrete_checks;
        quote! {
            #[allow(dead_code, deprecated, non_camel_case_types)]
            fn __fy_check_concrete_bounds #impl_generics () #resolved_where {
                fn __fy_assert_bound<#check_ident: ?::core::marker::Sized + #bound_tokens>() {}
                #(#checks)*
            }
        }
    }
}

/// Prepends a new lifetime parameter (such as `'__fy_a`) to an existing generic parameter list,
/// returning an `impl<...>` parameter sequence (safely handling trailing commas).
pub(crate) fn impl_params_with_lifetime(generics: &Generics, lt: &syn::Lifetime) -> TokenStream {
    let stripped = generics_without_defaults(generics);
    let params = stripped.params.iter();
    if stripped.params.is_empty() {
        quote!(<#lt>)
    } else {
        quote!(<#lt, #(#params),*>)
    }
}

/// Appends additional type parameters (such as `__FyL, __FyR`) to an existing generic parameter
/// list, returning an `impl<...>` parameter sequence (safely handling trailing commas).
pub(crate) fn impl_params_with_extra_types(
    generics: &Generics,
    extra: &[TokenStream],
) -> TokenStream {
    let stripped = generics_without_defaults(generics);
    let params = stripped.params.iter();
    if stripped.params.is_empty() {
        quote!(<#(#extra),*>)
    } else {
        quote!(<#(#params),*, #(#extra),*>)
    }
}

/// Helper for cross-carrier generic comparisons: keeps container lifetime parameters shared across
/// both sides (preventing rustc `E0283` ambiguity on lifetime-only fields and invariant-lifetime
/// mismatches), renames all type and `const` generic parameters for the RHS copy while strictly
/// separating type and `const` value namespaces, and merges both sides' `impl<...>` parameter
/// lists and `where` clauses in valid Rust order (all lifetimes first, both sides' type and
/// `const` parameters next, and extra parameters last).
pub(crate) struct CrossGenerics {
    type_map: HashMap<String, Ident>,
    const_map: HashMap<String, Ident>,
    /// RHS copy of the generics with defaults stripped, `Self` substituted, and all type/`const`
    /// parameters renamed (lifetime parameters remain shared).
    pub(crate) rhs_generics: Generics,
}

impl CrossGenerics {
    /// Builds a collision-free RHS renamed copy from the left view generics `left_view_generics`
    /// (which already have `Self` substituted).
    pub(crate) fn build(left_view_generics: &Generics) -> Self {
        let mut used_types_consts: HashSet<String> = left_view_generics
            .type_params()
            .map(|tp| strip_raw_ident(&tp.ident))
            .chain(
                left_view_generics
                    .const_params()
                    .map(|cp| strip_raw_ident(&cp.ident)),
            )
            .collect();

        let mut type_map = HashMap::new();
        let mut const_map = HashMap::new();

        for param in &left_view_generics.params {
            match param {
                GenericParam::Lifetime(_) => {}
                GenericParam::Type(tp) => {
                    let orig = strip_raw_ident(&tp.ident);
                    let mut candidate = format!("__FyR{orig}");
                    let mut idx = 1_usize;
                    while !used_types_consts.insert(candidate.clone()) {
                        candidate = format!("__FyR{orig}{idx}");
                        idx = idx.saturating_add(1);
                    }
                    type_map.insert(orig, Ident::new(&candidate, tp.ident.span()));
                }
                GenericParam::Const(cp) => {
                    let orig = strip_raw_ident(&cp.ident);
                    let mut candidate = format!("__FY_R_{orig}");
                    let mut idx = 1_usize;
                    while !used_types_consts.insert(candidate.clone()) {
                        candidate = format!("__FY_R_{orig}_{idx}");
                        idx = idx.saturating_add(1);
                    }
                    const_map.insert(orig, Ident::new(&candidate, cp.ident.span()));
                }
            }
        }

        let mut rhs_generics = generics_without_defaults(left_view_generics);
        let mut renamer = GenericParamRenamer {
            type_map: &type_map,
            const_map: &const_map,
            depth: 0,
            changed: false,
        };
        for param in &mut rhs_generics.params {
            match param {
                GenericParam::Lifetime(_) => {}
                GenericParam::Type(tp) => {
                    let orig = strip_raw_ident(&tp.ident);
                    if let Some(new_id) = type_map.get(&orig) {
                        tp.ident = new_id.clone();
                    }
                    for bound in &mut tp.bounds {
                        renamer.visit_type_param_bound_mut(bound);
                    }
                }
                GenericParam::Const(cp) => {
                    let orig = strip_raw_ident(&cp.ident);
                    if let Some(new_id) = const_map.get(&orig) {
                        cp.ident = new_id.clone();
                    }
                    renamer.visit_type_mut(&mut cp.ty);
                }
            }
        }
        if let Some(wc) = &mut rhs_generics.where_clause {
            let mut renamed_preds = syn::punctuated::Punctuated::new();
            for mut pred in core::mem::take(&mut wc.predicates) {
                renamer.changed = false;
                renamer.visit_where_predicate_mut(&mut pred);
                if renamer.changed {
                    renamed_preds.push(pred);
                }
            }
            if renamed_preds.is_empty() {
                rhs_generics.where_clause = None;
            } else {
                wc.predicates = renamed_preds;
            }
        }

        Self {
            type_map,
            const_map,
            rhs_generics,
        }
    }

    /// Renames all container type and `const` generic parameters in a field type to their RHS
    /// counterparts, returning `(rhs_type, referenced_type_or_const_param)`.
    pub(crate) fn rename_type(&self, ty: &Type) -> (Type, bool) {
        let mut cloned = ty.clone();
        let mut renamer = GenericParamRenamer {
            type_map: &self.type_map,
            const_map: &self.const_map,
            depth: 0,
            changed: false,
        };
        renamer.visit_type_mut(&mut cloned);
        (cloned, renamer.changed)
    }

    /// Assembles the combined `impl<...>` parameter list in valid Rust order (all shared lifetimes
    /// first, both sides' type/`const` parameters next, and extra parameters last).
    pub(crate) fn combined_impl_params(
        &self,
        left: &Generics,
        extra_types: &[TokenStream],
    ) -> TokenStream {
        let left_clean = generics_without_defaults(left);
        let mut lifetimes = Vec::new();
        let mut non_lifetimes = Vec::new();

        for p in &left_clean.params {
            match p {
                GenericParam::Lifetime(lp) => lifetimes.push(quote!(#lp)),
                GenericParam::Type(tp) => non_lifetimes.push(quote!(#tp)),
                GenericParam::Const(cp) => non_lifetimes.push(quote!(#cp)),
            }
        }
        for p in &self.rhs_generics.params {
            match p {
                GenericParam::Lifetime(_) => {}
                GenericParam::Type(tp) => non_lifetimes.push(quote!(#tp)),
                GenericParam::Const(cp) => non_lifetimes.push(quote!(#cp)),
            }
        }
        non_lifetimes.extend(extra_types.iter().cloned());

        let all: Vec<TokenStream> = lifetimes.into_iter().chain(non_lifetimes).collect();
        quote!(<#(#all),*>)
    }

    /// Merges the original LHS `where` clause, the renamed RHS `where` clause, and extra
    /// predicates.
    pub(crate) fn combined_where_clause(
        &self,
        left: &Generics,
        extra: Vec<WherePredicate>,
    ) -> Option<WhereClause> {
        let mut preds: Vec<WherePredicate> = left
            .where_clause
            .as_ref()
            .map_or_else(Vec::new, |wc| wc.predicates.iter().cloned().collect());
        if let Some(rwc) = &self.rhs_generics.where_clause {
            preds.extend(rwc.predicates.iter().cloned());
        }
        preds.extend(extra);
        if preds.is_empty() {
            None
        } else {
            Some(syn::parse_quote!(where #(#preds),*))
        }
    }

    /// Generates a fresh helper type parameter name (such as `__FyL` / `__FyR`) that collides with
    /// neither side's generic parameters.
    pub(crate) fn fresh_type_ident(&self, left: &Generics, base: &str) -> Ident {
        let mut used: HashSet<String> = left
            .type_params()
            .map(|tp| strip_raw_ident(&tp.ident))
            .chain(left.const_params().map(|cp| strip_raw_ident(&cp.ident)))
            .chain(
                self.rhs_generics
                    .type_params()
                    .map(|tp| strip_raw_ident(&tp.ident)),
            )
            .chain(
                self.rhs_generics
                    .const_params()
                    .map(|cp| strip_raw_ident(&cp.ident)),
            )
            .collect();
        let mut candidate = base.to_owned();
        let mut idx = 1_usize;
        while !used.insert(candidate.clone()) {
            candidate = format!("{base}_{idx}");
            idx = idx.saturating_add(1);
        }
        Ident::new(&candidate, Span::call_site())
    }
}

struct GenericParamRenamer<'a> {
    type_map: &'a HashMap<String, Ident>,
    const_map: &'a HashMap<String, Ident>,
    depth: usize,
    changed: bool,
}

impl GenericParamRenamer<'_> {
    fn rename_tokens(&mut self, ts: TokenStream) -> TokenStream {
        let mut out = Vec::new();
        let mut prev_punct: Option<char> = None;
        for tt in ts {
            match tt {
                TokenTree::Punct(p) => {
                    prev_punct = Some(p.as_char());
                    out.push(TokenTree::Punct(p));
                }
                TokenTree::Ident(id) => {
                    let key = strip_raw_ident(&id);
                    if matches!(prev_punct, Some('\'' | ':' | '.')) {
                        out.push(TokenTree::Ident(id));
                    } else if let Some(new_id) =
                        self.type_map.get(&key).or_else(|| self.const_map.get(&key))
                    {
                        self.changed = true;
                        out.push(TokenTree::Ident(new_id.clone()));
                    } else {
                        out.push(TokenTree::Ident(id));
                    }
                    prev_punct = None;
                }
                TokenTree::Group(g) => {
                    prev_punct = None;
                    let inner = self.rename_tokens(g.stream());
                    let mut ng = proc_macro2::Group::new(g.delimiter(), inner);
                    ng.set_span(g.span());
                    out.push(TokenTree::Group(ng));
                }
                other @ TokenTree::Literal(_) => {
                    prev_punct = None;
                    out.push(other);
                }
            }
        }
        out.into_iter().collect()
    }
}

impl VisitMut for GenericParamRenamer<'_> {
    fn visit_type_mut(&mut self, node: &mut Type) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        if let Type::Verbatim(ts) = node {
            let taken = core::mem::take(ts);
            *ts = self.rename_tokens(taken);
            return;
        }
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_type_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }

    fn visit_expr_mut(&mut self, node: &mut Expr) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        if let Expr::Verbatim(ts) = node {
            let taken = core::mem::take(ts);
            *ts = self.rename_tokens(taken);
            return;
        }
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_expr_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }

    fn visit_macro_mut(&mut self, node: &mut syn::Macro) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        let taken = core::mem::take(&mut node.tokens);
        node.tokens = self.rename_tokens(taken);
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_macro_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }

    fn visit_type_path_mut(&mut self, node: &mut syn::TypePath) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        if node.qself.is_none() && node.path.leading_colon.is_none() {
            let is_single = node.path.segments.len() == 1;
            if let Some(first) = node.path.segments.first_mut() {
                let key = strip_raw_ident(&first.ident);
                let new_id = if is_single {
                    self.type_map.get(&key).or_else(|| self.const_map.get(&key))
                } else {
                    self.type_map.get(&key)
                };
                if let Some(new_id) = new_id {
                    self.changed = true;
                    first.ident = new_id.clone();
                }
            }
        }
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_type_path_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }

    fn visit_expr_path_mut(&mut self, node: &mut syn::ExprPath) {
        if self.depth >= MAX_SELF_REPLACE_DEPTH {
            return;
        }
        if node.qself.is_none() && node.path.leading_colon.is_none() {
            let is_single = node.path.segments.len() == 1;
            if let Some(first) = node.path.segments.first_mut() {
                let key = strip_raw_ident(&first.ident);
                let map = if is_single {
                    self.const_map
                } else {
                    self.type_map
                };
                if let Some(new_id) = map.get(&key) {
                    self.changed = true;
                    first.ident = new_id.clone();
                }
            }
        }
        self.depth = self.depth.saturating_add(1);
        visit_mut::visit_expr_path_mut(self, node);
        self.depth = self.depth.saturating_sub(1);
    }
}
