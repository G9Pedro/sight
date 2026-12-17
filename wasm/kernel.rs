//! Single-threaded worker ABI. Input and result storage are owned by the module.
//! Copy the result before the next call. No caller-controlled Rust pointers.
#![allow(dead_code)]
#[path = "../src/error.rs"]
pub mod error;
pub use error::Error;
#[path = "../src/geom.rs"]
pub mod geom;
#[path = "../src/guide.rs"]
mod guide;
#[path = "../src/json.rs"]
pub mod json;
#[path = "../src/kernel.rs"]
mod kernel;
#[path = "../src/linalg.rs"]
pub mod linalg;
#[path = "../src/motion.rs"]
mod motion;
#[path = "../src/priors.rs"]
mod priors;
#[path = "../src/problem.rs"]
mod problem;
#[path = "../src/proof.rs"]
mod proof;
#[path = "../src/scene.rs"]
mod scene;
#[path = "../src/scheduler.rs"]
mod scheduler;
#[path = "../src/solve.rs"]
pub mod solve;

use crate::json::Value;
use std::cell::RefCell;

thread_local! {
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn reserve(len: usize) -> *mut u8 {
    INPUT.with_borrow_mut(|b| {
        b.clear();
        if len > 8 * 1024 * 1024 {
            return std::ptr::null_mut();
        }
        b.resize(len, 0);
        b.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn execute() -> *const u8 {
    let result = INPUT.with_borrow(|b| {
        let mut request: Value = crate::json::from_slice(b).map_err(|e| e.to_string())?;
        let input = request.get_mut("input").ok_or("missing input")?.take();
        kernel::dispatch(request["command"].as_str().ok_or("missing command")?, input)
    });
    OUTPUT.with_borrow_mut(|b| {
        let response = result.unwrap_or_else(|e| json!({"status":"unavailable","error":e}));
        *b = crate::json::to_vec(&response).unwrap_or_else(|_| {
            br#"{"status":"unavailable","error":"response serialization failed"}"#.to_vec()
        });
        b.as_ptr()
    })
}

#[no_mangle]
pub extern "C" fn result_len() -> usize {
    OUTPUT.with_borrow(Vec::len)
}
