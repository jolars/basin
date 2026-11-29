use basin::{CostFunction, Gradient};
use std::convert::Infallible;

struct OverflowQuadratic;

impl CostFunction for OverflowQuadratic {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;

    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        assert!(x.iter().all(|value| value.is_finite()));
        Ok((x[1] - 1.0_f64.next_down()).powi(2))
    }
}

impl Gradient for OverflowQuadratic {
    type Gradient = Vec<f64>;

    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(vec![0.0, 2.0 * (x[1] - 1.0_f64.next_down())])
    }
}

#[test]
fn more_thuente_bisects_an_overflowing_expansion_before_evaluation() {
    use basin::{
        LineSearch, LineSearchContext, LineSearchResult, MoreThuente, Problem,
    };

    let x = vec![f64::MAX, 1.0];
    let f = OverflowQuadratic.cost(&x).unwrap();
    let g = OverflowQuadratic.gradient(&x).unwrap();
    let d = vec![3e291, -2.1e-17];
    for search in [
        MoreThuente::new(),
        MoreThuente::new().alpha_init(4.0).stpmin(3.0),
    ] {
        let mut problem = Problem::new(OverflowQuadratic);
        let result = search
            .maxfev(1)
            .search(&mut LineSearchContext::new(&mut problem, &x, f, &g, &d))
            .unwrap();

        let LineSearchResult::Accepted {
            step,
            param,
            cost,
            gradient: Some(gradient),
        } = result
        else {
            panic!("expected an accepted evaluation");
        };
        assert_eq!(step, 3.0);
        assert_eq!(param, vec![f64::MAX, 1.0_f64.next_down()]);
        assert_eq!(cost, 0.0);
        assert_eq!(gradient, [0.0, 0.0]);
        assert_eq!(problem.counts().cost_evals, 1);
        assert_eq!(problem.counts().gradient_evals, 1);
    }
}

#[test]
fn more_thuente_skips_evaluation_if_all_changed_trials_overflow() {
    use basin::{
        LineSearch, LineSearchContext, LineSearchResult, MoreThuente, Problem,
    };

    let x = vec![f64::MAX, 1.0];
    let f = OverflowQuadratic.cost(&x).unwrap();
    let g = OverflowQuadratic.gradient(&x).unwrap();
    let d = vec![1e292, -2.1e-17];
    let mut problem = Problem::new(OverflowQuadratic);

    let result = MoreThuente::new()
        .search(&mut LineSearchContext::new(&mut problem, &x, f, &g, &d))
        .unwrap();

    assert_eq!(result, LineSearchResult::Step(0.0));
    assert_eq!(problem.counts().cost_evals, 0);
    assert_eq!(problem.counts().gradient_evals, 0);
}
