//! Values for blood/src/query_select_tests.blood: which elements `select_nth_unstable_by` keeps
//! among equals, and where it puts them.
use std::cell::RefCell;

fn digest(v: &[(f64, usize)]) -> u64 {
    v.iter().fold(14695981039346656037u64, |h, e| (h ^ e.1 as u64).wrapping_mul(1099511628211))
}

fn kept(values: impl Iterator<Item = u64>, k: usize) -> u64 {
    let mut v: Vec<(f64, usize)> = values.enumerate().map(|(i, x)| (x as f64, i)).collect();
    v.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
    digest(&v)
}

/// McIlroy's adversary: ranks decided while selecting, so that every pivot is a bad one.
fn killer(n: usize, k: usize) -> Vec<u64> {
    let state = RefCell::new((vec![n; n], 0usize, 0usize));
    let mut ids: Vec<usize> = (0..n).collect();
    ids.select_nth_unstable_by(k, |&a, &b| {
        let mut s = state.borrow_mut();
        if s.0[a] == n && s.0[b] == n {
            let x = if a == s.2 { a } else { b };
            s.0[x] = s.1;
            s.1 += 1;
        }
        if s.0[a] == n {
            s.2 = a;
        } else if s.0[b] == n {
            s.2 = b;
        }
        s.0[a].cmp(&s.0[b])
    });
    let s = state.into_inner();
    s.0.iter().map(|&x| x as u64).collect()
}

fn main() {
    for (n, cells) in [(18u64, 4u64), (60, 7), (500, 20), (500, 100000), (3000, 40), (20000, 900)] {
        for k in [1, n / 3, n - 2, n - 1] {
            let mut s = 88172645463325252u64;
            let next = (0..n).map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 33) % cells
            });
            print!("{}, ", kept(next, k as usize));
        }
        println!();
    }
    for k in [5usize, 200, 380] {
        let hard = killer(400, k);
        println!("({k}, {:?}, {}),", hard, kept(hard.iter().map(|x| x / 3), k));
    }
}
