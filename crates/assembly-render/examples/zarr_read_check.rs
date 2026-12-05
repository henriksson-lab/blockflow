//! Print a region checksum of a zarr array (to compare with Python zarr).
//! usage: zarr_read_check ARRAY_DIR t,c,z,y,x t,c,z,y,x(shape)
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arr = assembly_render::zarr::ZArray::open(&a[1]).unwrap();
    let p = |s: &str| {
        s.split(',')
            .map(|x| x.parse().unwrap())
            .collect::<Vec<usize>>()
    };
    let r = arr.read_region_u16(&p(&a[2]), &p(&a[3])).unwrap();
    let s: u64 = r.iter().map(|&v| v as u64).sum();
    let nz = r.iter().filter(|&&v| v != 0).count();
    println!("sum {s} nonzero {nz} n {}", r.len());
}
