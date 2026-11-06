//! Bounded immutable QSA metadata, not mutable KV payload or model state.
use crate::qwen_forward::contract::{Error, Result};
use std::{ops::Index, rc::Rc};
const RADIX: usize = 64;
const LEVEL: usize = 2;
pub(super) const MAX_ENTRIES: usize = 65536;
enum Node<T> {
    Branch(Vec<Rc<Node<T>>>),
    Leaf(Vec<Rc<T>>),
}
pub(super) struct Directory<T> {
    root: Option<Rc<Node<T>>>,
    len: usize,
}
impl<T> Clone for Directory<T> {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            len: self.len,
        }
    }
}
impl<T> Directory<T> {
    pub(super) fn new() -> Self {
        Self { root: None, len: 0 }
    }
    pub(super) fn len(&self) -> usize {
        self.len
    }
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub(super) fn get(&self, index: usize) -> Option<&Rc<T>> {
        if index >= self.len {
            return None;
        }
        let mut node = self.root.as_deref()?;
        for level in (1..=LEVEL).rev() {
            let Node::Branch(children) = node else {
                return None;
            };
            node = children.get((index >> (6 * level)) & (RADIX - 1))?.as_ref();
        }
        let Node::Leaf(values) = node else {
            return None;
        };
        values.get(index & (RADIX - 1))
    }
    pub(super) fn appended(&self, value: Rc<T>) -> Result<Self> {
        if self.len >= MAX_ENTRIES {
            return Err(Error::InvalidDimension);
        }
        let root = edit(self.root.as_ref(), LEVEL, self.len, value)?;
        Ok(Self {
            root: Some(root),
            len: self.len + 1,
        })
    }
    pub(super) fn replace_last(&self, value: Rc<T>) -> Result<Self> {
        let index = self.len.checked_sub(1).ok_or(Error::InvalidDimension)?;
        let root = edit(self.root.as_ref(), LEVEL, index, value)?;
        Ok(Self {
            root: Some(root),
            len: self.len,
        })
    }
    #[cfg(test)]
    pub(super) fn from_entries(entries: Vec<Rc<T>>) -> Result<Self> {
        if entries.len() > MAX_ENTRIES {
            return Err(Error::InvalidDimension);
        }
        let mut directory = Self::new();
        for value in entries {
            directory = directory.appended(value)?;
        }
        Ok(directory)
    }
    pub(super) fn iter(&self) -> DirectoryIter<'_, T> {
        DirectoryIter {
            directory: self,
            index: 0,
        }
    }
}
// Only the bounded path's metadata storage is allocated fallibly. Standard
// Rc headers retain Rust's existing allocation-abort behavior, as State did.
fn copy_entries<T>(entries: &[Rc<T>]) -> Result<Vec<Rc<T>>> {
    if entries.len() > RADIX {
        return Err(Error::InvalidDimension);
    }
    let mut copy = Vec::new();
    copy.try_reserve_exact(RADIX)
        .map_err(|_| Error::InputAllocation)?;
    copy.extend(entries.iter().cloned());
    Ok(copy)
}
fn edit<T>(
    node: Option<&Rc<Node<T>>>,
    level: usize,
    index: usize,
    value: Rc<T>,
) -> Result<Rc<Node<T>>> {
    let slot = (index >> (6 * level)) & (RADIX - 1);
    if level == 0 {
        let values = match node.map(Rc::as_ref) {
            Some(Node::Leaf(values)) => values.as_slice(),
            None => &[],
            _ => return Err(Error::InvalidDimension),
        };
        let mut next = copy_entries(values)?;
        if slot < next.len() {
            next[slot] = value
        } else if slot == next.len() {
            next.push(value)
        } else {
            return Err(Error::InvalidDimension);
        }
        return Ok(Rc::new(Node::Leaf(next)));
    }
    let children = match node.map(Rc::as_ref) {
        Some(Node::Branch(children)) => children.as_slice(),
        None => &[],
        _ => return Err(Error::InvalidDimension),
    };
    if slot > children.len() {
        return Err(Error::InvalidDimension);
    }
    let mut next = copy_entries(children)?;
    let child = edit(children.get(slot), level - 1, index, value)?;
    if slot < next.len() {
        next[slot] = child
    } else {
        next.push(child)
    }
    Ok(Rc::new(Node::Branch(next)))
}
pub(super) struct DirectoryIter<'a, T> {
    directory: &'a Directory<T>,
    index: usize,
}
impl<'a, T> Iterator for DirectoryIter<'a, T> {
    type Item = &'a Rc<T>;
    fn next(&mut self) -> Option<Self::Item> {
        let value = self.directory.get(self.index)?;
        self.index += 1;
        Some(value)
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.directory.len - self.index;
        (n, Some(n))
    }
}
impl<T> ExactSizeIterator for DirectoryIter<'_, T> {}
impl<'a, T> IntoIterator for &'a Directory<T> {
    type Item = &'a Rc<T>;
    type IntoIter = DirectoryIter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
impl<T> Index<usize> for Directory<T> {
    type Output = Rc<T>;
    fn index(&self, index: usize) -> &Self::Output {
        self.get(index).expect("QSA directory index out of bounds")
    }
}

#[cfg(test)]
#[path = "qsa_directory_sdet.rs"]
mod qsa_directory_sdet;
