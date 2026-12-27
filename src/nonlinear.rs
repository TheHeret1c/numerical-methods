const MAX_ITERATIONS: usize = 100;

pub struct RootResult {
    pub root: f64,
    pub iterations: usize,
    pub converged: bool,
}

pub fn f1(x: f64) -> f64 {
    x.powi(3) - 12.0 * x - 8.0
}

pub fn df1(x: f64) -> f64 {
    3.0 * x.powi(2) - 12.0
}

pub fn f2(x: f64) -> f64 {
    x.powi(3) + 4.0 * x - 6.0
}

pub fn df2(x: f64) -> f64 {
    3.0 * x.powi(2) + 4.0
}
pub fn newton(f: fn(f64) -> f64, df: fn(f64) -> f64, x0: f64, eps: f64) -> RootResult {
    let mut x = x0;
    let mut iter = 0;
    loop {
        let d = df(x);
        if d.abs() < 1e-12 {
            return RootResult {root: x, iterations: iter, converged: false};
        }
        let x_new = x - f(x) / d;
        iter += 1;
        if (x_new - x).abs() < eps {
            return RootResult {root: x_new, iterations: iter, converged: true};
        }
        if iter == MAX_ITERATIONS {
            return RootResult {root: x_new, iterations: iter, converged: false};
        }
        x = x_new;
    }
}

pub fn separate_roots(f: fn(f64) -> f64, a: f64, b: f64, h: f64) -> Vec<(f64, f64)> {
    let mut res = Vec::new();
    let n = ((b - a) / h).ceil() as usize;
    for i in 0..n {
        let x = a + i as f64 * h;
        let x2 = (x + h).min(b);
        if f(x) * f(x2) < 0.0 {
            res.push((x, x2));
        }
    }
    res
}

pub fn dichotomy(f: fn(f64) -> f64, mut a: f64, mut b: f64, eps: f64) -> RootResult {
    let mut x0 = (a + b) / 2f64;
    let mut iter = 0;
    while b - a > eps {
        if f(x0) == 0.0 { break; }
        if f(a) * f(x0) < 0.0 {
            b = x0;
        }
        else {
            a = x0;
        }

        x0 = (a + b) / 2f64;
        iter += 1;
    }
    RootResult {root: x0, iterations: iter, converged: true}
}

pub fn chord(f: fn(f64) -> f64, mut a: f64, mut b: f64, eps: f64) -> RootResult {
    let mut c = a - f(a) * (b - a) / (f(b) - f(a));
    let mut iter = 0;
    while f(c).abs() > eps {
        if f(a) * f(c) < 0.0 {
            b = c;
        }
        else {
            a = c;
        }

        c = a - f(a) * (b - a) / (f(b) - f(a));
        iter += 1;
    }
    RootResult {root: c, iterations: iter, converged: true}
}