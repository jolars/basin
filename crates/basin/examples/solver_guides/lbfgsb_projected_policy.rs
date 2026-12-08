use basin::solver::lbfgs::model_strategy::ProjectedSearch;
use basin::{Lbfgsb, line_search::projected_armijo::ProjectedArmijo};

fn main() {
    let solver = Lbfgsb::<Vec<f64>>::new()
        .with_compact_model()
        .with_projected_search(ProjectedSearch::Armijo(
            ProjectedArmijo::new().with_fused_evaluations(),
        ));

    assert!(solver.curvature_retention());
}
