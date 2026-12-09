//! The file list's state, without drawing: where it is, what it shows in which order,
//! what is selected, the keyboard cursor, back/forward history, type-to-find. Every
//! operation is a method, so that tests drive it directly.

use crate::browse::{sort_view, Item, SortKey};
use crate::location::Location;

/// How a new listing arrived (what it does to the history).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavKind {
    /// a new place: the current one goes onto the back stack
    New,
    Back,
    Forward,
    /// the same place again (F5, after a job): selection and cursor are kept
    Refresh,
}

/// Seconds after the last key press when type-to-find starts a new search.
pub const FIND_PAUSE: f64 = 1.0;

pub struct Explorer {
    pub location: Location,
    pub items: Vec<Item>,
    /// indices into `items`, in the order shown (hidden items left out unless shown)
    pub view: Vec<usize>,
    /// view position of each item (`usize::MAX`: not shown)
    pos: Vec<usize>,
    pub selected: Vec<bool>,
    n_selected: usize,
    /// the row the keyboard is on (an item index)
    pub cursor: Option<usize>,
    /// start of a Shift range (an item index)
    anchor: Option<usize>,
    pub sort: SortKey,
    pub ascending: bool,
    pub show_hidden: bool,
    pub back: Vec<Location>,
    pub forward: Vec<Location>,
    find: String,
    find_at: f64,
    /// a view row the list should scroll to (taken by the drawing code)
    pub scroll_to: Option<usize>,
    /// the place being read right now (the list still shows the previous one)
    pub loading: Option<Location>,
    /// the address bar's text (it can be edited; Escape or a new place resets it)
    pub address: String,
    /// a listing has arrived at least once
    pub ready: bool,
}

impl Explorer {
    pub fn new(start: Location) -> Explorer {
        Explorer {
            address: start.address(),
            location: start,
            items: Vec::new(),
            view: Vec::new(),
            pos: Vec::new(),
            selected: Vec::new(),
            n_selected: 0,
            cursor: None,
            anchor: None,
            sort: SortKey::Name,
            ascending: true,
            show_hidden: false,
            back: Vec::new(),
            forward: Vec::new(),
            find: String::new(),
            find_at: f64::NEG_INFINITY,
            scroll_to: None,
            loading: None,
            ready: false,
        }
    }

    /// Show a new listing. `select`: names to select (and put the cursor on the first);
    /// with `NavKind::Refresh` and no names, the old selection is kept by name.
    pub fn set_listing(&mut self, location: Location, items: Vec<Item>, how: NavKind, select: &[String]) {
        let keep: Vec<String> = if how == NavKind::Refresh && select.is_empty() && location == self.location { self.selected_items().map(|i| i.name.clone()).collect() } else { select.to_vec() };
        let cursor_name = if how == NavKind::Refresh && select.is_empty() { self.cursor.map(|c| self.items[c].name.clone()) } else { None };
        match how {
            NavKind::New if location != self.location && self.ready => {
                self.back.push(self.location.clone());
                self.forward.clear();
            }
            NavKind::Back => {
                self.forward.push(self.location.clone());
                self.back.pop();
            }
            NavKind::Forward => {
                self.back.push(self.location.clone());
                self.forward.pop();
            }
            _ => {}
        }
        self.location = location;
        self.address = self.location.address();
        self.items = items;
        self.selected = vec![false; self.items.len()];
        self.n_selected = 0;
        self.cursor = None;
        self.anchor = None;
        self.loading = None;
        self.ready = true;
        self.rebuild();
        self.select_names(&keep);
        if let Some(n) = cursor_name {
            if let Some(i) = self.items.iter().position(|it| it.name == n) {
                self.cursor = Some(i);
            }
        }
        if self.cursor.is_none() && how != NavKind::Refresh {
            self.scroll_to = Some(0);
        }
    }

    /// Select exactly these names; the cursor goes to the first one found.
    pub fn select_names(&mut self, names: &[String]) {
        self.clear_selection();
        let mut first = None;
        for n in names {
            if let Some(i) = self.items.iter().position(|it| &it.name == n) {
                if self.pos[i] != usize::MAX {
                    self.set_sel(i, true);
                    if first.is_none_or(|f: usize| self.pos[i] < self.pos[f]) {
                        first = Some(i);
                    }
                }
            }
        }
        if let Some(f) = first {
            self.cursor = Some(f);
            self.anchor = Some(f);
            self.scroll_to = Some(self.pos[f]);
        }
    }

    /// Order and filter again (after a change of sort or of "show hidden").
    fn rebuild(&mut self) {
        self.view = (0..self.items.len()).filter(|&i| self.show_hidden || !self.items[i].hidden).collect();
        sort_view(&self.items, &mut self.view, self.sort, self.ascending);
        self.pos = vec![usize::MAX; self.items.len()];
        for (p, &i) in self.view.iter().enumerate() {
            self.pos[i] = p;
        }
        // what is not shown cannot stay selected
        for i in 0..self.items.len() {
            if self.pos[i] == usize::MAX && self.selected[i] {
                self.set_sel(i, false);
            }
        }
        if self.cursor.is_some_and(|c| self.pos[c] == usize::MAX) {
            self.cursor = None;
        }
    }

    /// A click on a column title: that column, or the other direction if it already is.
    pub fn sort_by(&mut self, key: SortKey) {
        if self.sort == key {
            self.ascending = !self.ascending;
        } else {
            self.sort = key;
            self.ascending = true;
        }
        self.rebuild();
        if let Some(c) = self.cursor {
            self.scroll_to = Some(self.pos[c]);
        }
    }

    pub fn set_sort(&mut self, key: SortKey, ascending: bool) {
        self.sort = key;
        self.ascending = ascending;
        self.rebuild();
    }

    pub fn set_show_hidden(&mut self, show: bool) {
        self.show_hidden = show;
        self.rebuild();
    }

    fn set_sel(&mut self, i: usize, on: bool) {
        if self.selected[i] != on {
            self.selected[i] = on;
            if on {
                self.n_selected += 1;
            } else {
                self.n_selected -= 1;
            }
        }
    }

    pub fn clear_selection(&mut self) {
        for s in self.selected.iter_mut() {
            *s = false;
        }
        self.n_selected = 0;
    }

    pub fn select_all(&mut self) {
        for p in 0..self.view.len() {
            self.set_sel(self.view[p], true);
        }
    }

    pub fn invert_selection(&mut self) {
        for p in 0..self.view.len() {
            let i = self.view[p];
            self.set_sel(i, !self.selected[i]);
        }
    }

    /// A click on a row (view position). `toggle`: Ctrl/Cmd held; `range`: Shift held.
    pub fn click(&mut self, row: usize, toggle: bool, range: bool) {
        let Some(&i) = self.view.get(row) else { return };
        if range {
            let a = self.anchor.map(|a| self.pos[a]).filter(|p| *p != usize::MAX).unwrap_or(row);
            if !toggle {
                self.clear_selection();
            }
            for p in a.min(row)..=a.max(row) {
                self.set_sel(self.view[p], true);
            }
        } else if toggle {
            self.set_sel(i, !self.selected[i]);
            self.anchor = Some(i);
        } else {
            self.clear_selection();
            self.set_sel(i, true);
            self.anchor = Some(i);
        }
        self.cursor = Some(i);
    }

    /// A right click: a row outside the selection becomes the selection; inside it, the
    /// selection stays (the menu then acts on all of it).
    pub fn right_click(&mut self, row: usize) {
        let Some(&i) = self.view.get(row) else { return };
        if !self.selected[i] {
            self.click(row, false, false);
        }
        self.cursor = Some(i);
    }

    /// Arrow keys, Page Up/Down: move the cursor by `delta` rows. `extend`: Shift (select
    /// from the anchor); `only_cursor`: Ctrl (move without selecting).
    pub fn move_by(&mut self, delta: isize, extend: bool, only_cursor: bool) {
        if self.view.is_empty() {
            return;
        }
        let cur = self.cursor.map(|c| self.pos[c]).filter(|p| *p != usize::MAX);
        let target = match cur {
            None => {
                if delta < 0 {
                    self.view.len() - 1
                } else {
                    0
                }
            }
            Some(p) => (p as isize + delta).clamp(0, self.view.len() as isize - 1) as usize,
        };
        self.move_to(target, extend, only_cursor);
    }

    /// Home / End.
    pub fn move_to_end(&mut self, end: bool, extend: bool, only_cursor: bool) {
        if !self.view.is_empty() {
            self.move_to(if end { self.view.len() - 1 } else { 0 }, extend, only_cursor);
        }
    }

    fn move_to(&mut self, row: usize, extend: bool, only_cursor: bool) {
        let i = self.view[row];
        if extend {
            let a = self.anchor.map(|a| self.pos[a]).filter(|p| *p != usize::MAX).unwrap_or(row);
            if !only_cursor {
                self.clear_selection();
            }
            for p in a.min(row)..=a.max(row) {
                self.set_sel(self.view[p], true);
            }
        } else if !only_cursor {
            self.clear_selection();
            self.set_sel(i, true);
            self.anchor = Some(i);
        }
        self.cursor = Some(i);
        self.scroll_to = Some(row);
    }

    /// Space with Ctrl: toggle the row under the cursor.
    pub fn toggle_cursor(&mut self) {
        if let Some(c) = self.cursor {
            self.set_sel(c, !self.selected[c]);
            self.anchor = Some(c);
        }
    }

    /// Type-to-find: letters typed in quick succession jump to the first name that starts
    /// with them; the same letter again moves on to the next such name.
    pub fn type_to_find(&mut self, text: &str, now: f64) -> bool {
        if now - self.find_at > FIND_PAUSE {
            self.find.clear();
        }
        self.find_at = now;
        self.find.push_str(&text.to_lowercase());
        let same_letter = self.find.chars().count() > 1 && self.find.chars().all(|c| Some(c) == self.find.chars().next());
        let needle: String = if same_letter { self.find.chars().take(1).collect() } else { self.find.clone() };
        let n = self.view.len();
        if n == 0 {
            return false;
        }
        let cur = self.cursor.map(|c| self.pos[c]).filter(|p| *p != usize::MAX);
        // a fresh search starts at the cursor; repeating the letter starts after it
        let start = match cur {
            Some(p) if needle.chars().count() == 1 && (same_letter || self.find.chars().count() == 1) => p + 1,
            Some(p) => p,
            None => 0,
        };
        for k in 0..n {
            let row = (start + k) % n;
            if self.items[self.view[row]].key.starts_with(&needle) {
                self.move_to(row, false, false);
                return true;
            }
        }
        false
    }

    pub fn selected_count(&self) -> usize {
        self.n_selected
    }

    /// The selected items, in the order shown.
    pub fn selected_items(&self) -> impl Iterator<Item = &Item> {
        self.view.iter().filter(|&&i| self.selected[i]).map(|&i| &self.items[i])
    }

    /// Bytes of the selected files (folders on disk count nothing; inside an archive a
    /// folder counts what is below it).
    pub fn selected_bytes(&self) -> u64 {
        self.selected_items().filter_map(|i| i.size).sum()
    }

    pub fn shown_count(&self) -> usize {
        self.view.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.view.iter().filter_map(|&i| self.items[i].size).sum()
    }

    pub fn row_of(&self, item: usize) -> Option<usize> {
        self.pos.get(item).copied().filter(|p| *p != usize::MAX)
    }

    pub fn cursor_row(&self) -> Option<usize> {
        self.cursor.and_then(|c| self.row_of(c))
    }

    pub fn item_at(&self, row: usize) -> Option<&Item> {
        self.view.get(row).map(|&i| &self.items[i])
    }

    pub fn find_name(&self, name: &str) -> Option<usize> {
        self.items.iter().position(|i| i.name == name)
    }

    pub fn reset_address(&mut self) {
        self.address = self.location.address();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browse::ItemKind;
    use std::path::PathBuf;

    fn items(names: &[&str]) -> Vec<Item> {
        names
            .iter()
            .map(|n| {
                let (n, kind) = match n.strip_suffix('/') {
                    Some(d) => (d, ItemKind::Folder),
                    None => (*n, ItemKind::File),
                };
                let mut it = Item::new(n.to_string(), PathBuf::from("/x").join(n), String::new(), kind);
                it.size = (kind == ItemKind::File).then_some(n.len() as u64 * 100);
                it.hidden = n.starts_with('.');
                it
            })
            .collect()
    }

    fn names(e: &Explorer) -> Vec<String> {
        e.selected_items().map(|i| i.name.clone()).collect()
    }

    fn sample() -> Explorer {
        let mut e = Explorer::new(Location::Dir("/x".into()));
        e.set_listing(Location::Dir("/x".into()), items(&["b.txt", "Letters/", "a.txt", ".hidden", "c.tnc", "apple.txt", "Zoo/"]), NavKind::New, &[]);
        e
    }

    #[test]
    fn order_hidden_and_sorting() {
        let mut e = sample();
        let shown: Vec<&str> = e.view.iter().map(|&i| e.items[i].name.as_str()).collect();
        assert_eq!(shown, ["Letters", "Zoo", "a.txt", "apple.txt", "b.txt", "c.tnc"]);
        e.set_show_hidden(true);
        assert_eq!(e.shown_count(), 7);
        e.click(2, false, false);
        assert_eq!(names(&e), [".hidden"]);
        e.set_show_hidden(false);
        assert_eq!(e.selected_count(), 0, "a hidden item cannot stay selected");
        e.sort_by(SortKey::Name);
        let shown: Vec<&str> = e.view.iter().map(|&i| e.items[i].name.as_str()).collect();
        assert_eq!(shown, ["Zoo", "Letters", "c.tnc", "b.txt", "apple.txt", "a.txt"], "descending, folders still first");
        e.sort_by(SortKey::Size);
        assert!(e.ascending);
    }

    #[test]
    fn mouse_selection() {
        let mut e = sample();
        e.click(2, false, false); // a.txt
        e.click(4, false, true); // shift: a.txt..b.txt
        assert_eq!(names(&e), ["a.txt", "apple.txt", "b.txt"]);
        e.click(0, true, false); // ctrl: add Letters
        assert_eq!(e.selected_count(), 4);
        e.click(3, true, false); // ctrl: drop apple
        assert_eq!(names(&e), ["Letters", "a.txt", "b.txt"]);
        assert_eq!(e.selected_bytes(), 500 + 500);
        e.click(5, false, true); // shift from the last ctrl-click (apple) to c.tnc
        assert_eq!(names(&e), ["apple.txt", "b.txt", "c.tnc"]);
        e.right_click(4);
        assert_eq!(e.selected_count(), 3, "right click inside the selection keeps it");
        e.right_click(0);
        assert_eq!(names(&e), ["Letters"]);
        e.select_all();
        assert_eq!(e.selected_count(), 6);
        e.invert_selection();
        assert_eq!(e.selected_count(), 0);
    }

    #[test]
    fn keyboard_selection_and_find() {
        let mut e = sample();
        e.move_by(1, false, false);
        assert_eq!(names(&e), ["Letters"]);
        e.move_by(2, false, false);
        assert_eq!(names(&e), ["a.txt"]);
        e.move_by(2, true, false);
        assert_eq!(names(&e), ["a.txt", "apple.txt", "b.txt"]);
        e.move_by(-10, false, false);
        assert_eq!(names(&e), ["Letters"]);
        e.move_to_end(true, false, false);
        assert_eq!(names(&e), ["c.tnc"]);
        assert_eq!(e.scroll_to, Some(5));
        e.move_by(-1, false, true); // ctrl: only the cursor moves
        assert_eq!(names(&e), ["c.tnc"]);
        e.toggle_cursor();
        assert_eq!(names(&e), ["b.txt", "c.tnc"]);
        // type to find
        e.type_to_find("a", 10.0);
        assert_eq!(names(&e), ["a.txt"]);
        e.type_to_find("p", 10.3);
        assert_eq!(names(&e), ["apple.txt"], "ap…");
        e.type_to_find("z", 12.0);
        assert_eq!(names(&e), ["Zoo"], "a pause starts a new search");
        e.type_to_find("a", 14.0);
        e.type_to_find("a", 14.2);
        assert_eq!(names(&e), ["apple.txt"], "the same letter again goes to the next match");
        assert!(!e.type_to_find("q", 20.0));
    }

    #[test]
    fn history_and_refresh() {
        let mut e = sample();
        e.click(4, false, false);
        e.set_listing(Location::Dir("/x".into()), items(&["b.txt", "new.tnc", "a.txt"]), NavKind::Refresh, &[]);
        assert_eq!(names(&e), ["b.txt"], "refresh keeps the selection by name");
        assert!(e.back.is_empty());
        e.set_listing(Location::Dir("/x/Letters".into()), items(&["one.txt"]), NavKind::New, &[]);
        assert_eq!(e.back, [Location::Dir("/x".into())]);
        assert_eq!(e.selected_count(), 0);
        e.set_listing(Location::Dir("/x".into()), items(&["b.txt", "Letters/"]), NavKind::Back, &["Letters".to_string()]);
        assert_eq!(names(&e), ["Letters"], "going back selects where one came from");
        assert!(e.back.is_empty());
        assert_eq!(e.forward, [Location::Dir("/x/Letters".into())]);
        assert_eq!(e.address, "/x");
        e.set_listing(Location::Dir("/x/Letters".into()), items(&["one.txt"]), NavKind::Forward, &[]);
        assert_eq!((e.back.len(), e.forward.len()), (1, 0));
        e.set_listing(Location::Dir("/x".into()), items(&["b.txt", "Letters/"]), NavKind::Back, &[]);
        assert_eq!(e.forward.len(), 1);
        e.set_listing(Location::Dir("/x/new".into()), Vec::new(), NavKind::New, &[]);
        assert!(e.forward.is_empty(), "a new place clears forward");
        e.move_by(1, false, false);
        assert_eq!(e.selected_count(), 0, "nothing to move to in an empty folder");
    }

    #[test]
    fn fifty_thousand_rows() {
        let many: Vec<Item> = (0..50_000).map(|i| Item::new(format!("file{i}.txt"), PathBuf::from(format!("/m/file{i}.txt")), String::new(), ItemKind::File)).collect();
        let t = std::time::Instant::now();
        let mut e = Explorer::new(Location::Dir("/m".into()));
        e.set_listing(Location::Dir("/m".into()), many, NavKind::New, &[]);
        e.select_all();
        e.sort_by(SortKey::Name);
        assert_eq!(e.selected_count(), 50_000);
        assert_eq!(e.item_at(0).unwrap().name, "file49999.txt");
        assert!(e.type_to_find("file1", 1.0));
        // generous: this is about not being quadratic, not about speed
        assert!(t.elapsed().as_secs_f64() < 5.0, "{:?}", t.elapsed());
    }
}
