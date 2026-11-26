//! The L0 handle model (level_zero_driver include/l0_handler.hpp + the
//! `struct _ze_*_handle_t : L0::_ze_generic_handle_t {}` declarations in
//! each source/*.hpp).
//!
//! In the C++ every object IS its handle: `toHandle()` returns `this` and
//! `fromHandle()` is a static_cast. The Rust translation keeps the same
//! model: each object is heap-allocated (Box::into_raw) and the ze handle
//! is the raw pointer to the object; `from_handle` re-derives the &T.
//! Context-owned objects (CommandQueue, CommandList, EventPool, Metric*
//! — context.hpp:118-127 appendObject/removeObject) live in the Context's
//! object map keyed by pointer, exactly like the C++
//! `std::unordered_map<void *, std::unique_ptr<IContextObject>>`.

use std::ffi::c_void;

/// l0_handler.hpp IContextObject — type-erased context-owned object.
pub trait ContextObject {}

/// Generic handle cast helpers (the C++ static_cast<> in fromHandle).
pub unsafe fn from_handle<T>(handle: *mut c_void) -> Option<&'static T> {
    if handle.is_null() {
        return None;
    }
    Some(unsafe { &*(handle as *mut T) })
}

pub unsafe fn from_handle_mut<T>(handle: *mut c_void) -> Option<&'static mut T> {
    if handle.is_null() {
        return None;
    }
    Some(unsafe { &mut *(handle as *mut T) })
}

pub fn to_handle<T>(obj: &T) -> *mut c_void {
    obj as *const T as *mut c_void
}

/// The C++ nested-structs walker (include/nested_structs_handler.hpp):
/// walks a pNext chain applying `f` to each node; `f` returns the next
/// pointer (normally node->pNext) or None to abort the walk. Returns false
/// when the handler aborted (handleNestedStructs returns bool).
pub unsafe fn handle_nested_structs<F>(mut p_next: *mut c_void, mut f: F) -> bool
where
    F: FnMut(*mut c_void) -> Option<*mut c_void>,
{
    while !p_next.is_null() {
        match f(p_next) {
            Some(next) => p_next = next,
            None => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dummy(u32);
    impl ContextObject for Dummy {}

    #[test]
    fn handle_roundtrip() {
        let d = Box::into_raw(Box::new(Dummy(7)));
        let h = d as *mut c_void;
        let r = unsafe { from_handle::<Dummy>(h) }.unwrap();
        assert_eq!(r.0, 7);
        assert!(unsafe { from_handle::<Dummy>(std::ptr::null_mut()) }.is_none());
        unsafe { drop(Box::from_raw(d)) };
    }

    #[test]
    fn nested_structs_walk() {
        #[repr(C)]
        struct Node {
            stype: u32,
            p_next: *mut c_void,
        }
        let mut c = Node {
            stype: 3,
            p_next: std::ptr::null_mut(),
        };
        let mut b = Node {
            stype: 2,
            p_next: &mut c as *mut Node as *mut c_void,
        };
        let a = Node {
            stype: 1,
            p_next: &mut b as *mut Node as *mut c_void,
        };
        let mut seen = vec![];
        let ok = unsafe {
            handle_nested_structs(a.p_next, |p| {
                let n = &*(p as *mut Node);
                seen.push(n.stype);
                Some(n.p_next)
            })
        };
        assert!(ok);
        // The walk starts at the first pNext node (like the C++ walker).
        assert_eq!(seen, vec![2, 3]);
        // Abort path (handler returns None → false)
        let ok = unsafe {
            handle_nested_structs(a.p_next, |p| {
                let n = &*(p as *mut Node);
                if n.stype == 2 {
                    None
                } else {
                    Some(n.p_next)
                }
            })
        };
        assert!(!ok);
    }
}
