use blockflow::{assemble::PlanBuilder, env::ArrayEnvironment,
    geometry::BlockGrid, op::Chain, ops::SmoothOp,
    strategy::{execute_phases, Hints}, voxels::Voxels, Dtype};

fn main() -> blockflow::error::Result<()> {
    let shape = [16, 32, 32];
    let block = [8, 16, 16];
    let mut input = Voxels::zeros(Dtype::F64, shape)?;
    input.view_mut::<f64>()?[[8, 16, 16]] = 1.0;

    let mut builder = PlanBuilder::new(
        shape, Dtype::F64, BlockGrid::new(shape, block)?);
    builder.pixels(Chain::op(SmoothOp::isotropic("smooth", 1.0, 3.0)?))?;
    let assembly = builder.finish()?;
    let environment = ArrayEnvironment::for_decomposition(
        input, &assembly.decomposition, block)?;
    execute_phases("first-pipeline", &assembly.workflow,
        &assembly.decomposition, &Hints::default(), &environment,
        &[], &assembly.work())?;

    let output = environment.output();
    println!("centre = {}", output.view::<f64>()?[[8, 16, 16]]);
    Ok(())
}
