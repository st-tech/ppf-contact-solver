// File: main.rs
// Code: Claude Code and Codex
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

mod angle_map;
mod args;
mod backend;
mod builder;
mod cosserat;
// The neutral driver: the Newton loop, the linear solve, the assembly order and
// every dispatch decision, written once and driven through the `Device` seam.
// It defines the `extern "C"` surface the unconditional declarations in
// `backend.rs`, `main.rs` and `status_writer.rs` bind to, so not one call site
// moves when it is the thing running.
//
// UNGATED: every backend `build.rs` can select links an implementation of the
// seam for the driver to drive, since the C++ orchestrators are deleted.
mod driver;
mod env_options;
mod cvec;
mod cvecvec;
mod data;
mod fluid_sim;
mod fluid_sim_frame;
mod force_field;
mod join;
mod mesh;
mod plastic_state;
mod raw_vec;
mod scene;
mod ease_rest;
mod seam_bend;
mod stitch_line;
#[cfg(unix)]
mod signal_sidecar;
mod statistics;
mod status_writer;
mod triutils;
mod union_find;

use ppf_cts_disk::PathExt as _;
use args::{ProgramArgs, SimArgs};
use backend::MeshSet;
use clap::Parser;
use data::{DataSet, EdgeParam, EdgeProp, ParamSet};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use log::*;
use log4rs::append::console::ConsoleAppender;
use log4rs::config::{Appender, Config, Root};
use log4rs::encode::pattern::PatternEncoder;
use mesh::Mesh as SimMesh;
use rayon::prelude::*;
use scene::Scene;
use std::collections::HashMap;
use std::ffi::CString;
use std::io::{Read, Write};
use std::os::raw::c_char;
use {builder::Props, cvec::CVec};

extern crate nalgebra as na;

extern "C" {
    fn set_log_path(data_dir: *const c_char);
}

/// The exit status of `--probe` when this build has no usable device here. Not
/// 1, which a panic or a refused argument also produces, so a crash is never
/// read as the answer "unusable".
const PROBE_UNUSABLE: i32 = 3;

/// `--probe`: whether this binary can run on this machine, answered by the
/// backend itself.
///
/// A distribution carries one directory per backend, and choosing among them
/// needs "this backend has a usable device here", which only the backend can
/// say. The answer is the preflight a session runs (`check_gpu`), which carries
/// the precise refusals, followed by opening the device through the constructor
/// a run uses, with its failure reported instead of panicked on.
///
/// The output is `key: value` lines on stdout, which the frontend's backend
/// resolution reads: `backend`, `linked` where a library is linked, `stamp`
/// (`ppf_cts_formats::SOURCE_STAMP`), then `device` with exit 0 or `unusable`
/// with [`PROBE_UNUSABLE`].
fn probe() -> i32 {
    println!("backend: {}", env!("PPF_BACKEND"));
    #[cfg(abi_backend_linked)]
    {
        println!("linked: {}", ppf_cts_compute::abi::linked_backend_name());
    }
    println!("stamp: {}", ppf_cts_formats::SOURCE_STAMP);
    if let Err(error) = ppf_cts_core::utils::check_gpu() {
        println!("unusable: {error}");
        return PROBE_UNUSABLE;
    }
    match driver::probe_device() {
        Ok(name) => {
            println!("device: {name}");
            0
        }
        Err(fault) => {
            println!("unusable: {fault}");
            PROBE_UNUSABLE
        }
    }
}

fn main() {
    // WHETHER THIS BINARY CAN RUN HERE; see `probe`. Handled before the
    // argument parser for the same reason `--backend` below is.
    if std::env::args().any(|argument| argument == "--probe") {
        std::process::exit(probe());
    }
    // WHICH BACKEND THIS BINARY IS, asked of the artifact itself.
    //
    // Every backend links this same executable name, because launch scripts,
    // the Windows batch files and the CI runners invoke it by that name, so
    // neither the path nor the file name says what is inside it. `build.rs`
    // compiles the answer in and this prints it. Handled before the argument
    // parser, which knows nothing of this flag and would reject it.
    if std::env::args().any(|argument| argument == "--backend") {
        // TWO ANSWERS, AND THE SECOND IS THE ONE THAT CAN DISAGREE.
        //
        // `PPF_BACKEND` is what `build.rs` SELECTED. It is not evidence about
        // what the binary can CALL: a build whose `abi_backend_linked` cfg is
        // missed on one platform still reports `cuda` from this string while
        // running the whole solve on the host renderings. A build-time label
        // cannot catch that, since it is produced by the very step that went
        // wrong.
        //
        // `be_backend_name` is answered by the LOADED library, so it reports
        // what is actually linked. When a library is linked, both are printed
        // and a disagreement is named rather than hidden. One source can build
        // for two platforms (a HIP backend compiles for AMD and, through nvcc,
        // for NVIDIA), so "selected rocm" and "linked hip-nvidia" are both true
        // and mean different things.
        println!("{}", env!("PPF_BACKEND"));
        #[cfg(abi_backend_linked)]
        {
            let linked = ppf_cts_compute::abi::linked_backend_name();
            if linked != env!("PPF_BACKEND") {
                println!("linked: {linked}");
            }
        }
        return;
    }
    let mut program_args = ProgramArgs::parse();
    // A PACKAGED TREE'S SOLVER WRITES ONLY INSIDE IT: the caches and the
    // temporary directory its libraries pick are pointed inside the tree, and
    // an output directory outside it is refused. Before anything else runs, so
    // no thread exists yet while the environment is set.
    if let Err(message) = ppf_cts_core::datamodel::app::guard_packaged_process(&[(
        "the solver's --output",
        std::path::Path::new(&program_args.output),
    )]) {
        eprintln!("{message}");
        std::process::exit(1);
    }
    // `--load -1` is the "resume from latest checkpoint" sentinel the
    // server emits when the user clicks Resume (see
    // ppf-cts-server::executor::solver::launch_solver). The rest of
    // this binary keys off `program_args.load > 0` for the resume
    // path, so resolve the sentinel to a real frame index before
    // anything reads it. Without this, `--load -1` falls into the
    // fresh-start branch, and the discard past the resume point would
    // start at index 0, which destroys the very checkpoint and vert
    // frames the user wanted to resume from.
    if program_args.load < 0 {
        let output_dir = std::path::Path::new(&program_args.output);
        let saved = ppf_cts_core::datamodel::list_saved_states(output_dir);
        match saved.into_iter().max() {
            Some(n) => {
                program_args.load = n as i32;
            }
            None => {
                eprintln!(
                    "--load {} (resume from latest) but no state_<N>.bin.gz found in {}",
                    program_args.load, program_args.output
                );
                std::process::exit(1);
            }
        }
    }
    // A resume's first record names the frame it loads, when there is a
    // checkpoint to load it from; one without is refused before it discards
    // anything.
    let loads_checkpoint = program_args.load > 0
        && std::path::Path::new(&program_args.output)
            .join(ppf_cts_formats::files::state_filename(program_args.load))
            .disk_exists();
    let start_frame = if loads_checkpoint { program_args.load } else { 0 };
    // THE SESSION IS TAKEN BEFORE ANYTHING OF IT IS TOUCHED. A solver of the
    // session still running holds its liveness lock; this run is refused
    // beside it, and the wipe of a fresh run, which came first before, would
    // have removed that run's frames, record and lock.
    let session = match claim_output(&program_args, start_frame) {
        Ok(session) => session,
        Err(refusal) => {
            // Nothing of the session is this run's, so no record is written:
            // the refusal goes to stderr, which the server and the frontend
            // quote with the launch's end.
            eprintln!("{refusal}");
            std::process::exit(status_writer::SESSION_REFUSED_EXIT);
        }
    };
    // Initialize the logger before emitting any diagnostics. The git
    // and float info! lines below route to the global NOP logger until log4rs is installed inside
    // setup(), so they are silently dropped if setup() runs later.
    // setup() only reads program_args (load/output, both resolved by
    // the --load block above) and operates on args.output, while
    // Scene::new below reads args.path, so there is no read-after-delete
    // hazard from running setup() first.
    setup(&program_args);

    // Begin the structured status record over the session taken above,
    // before any backend work, so the lock covers the whole compute lifetime
    // and a fresh run never reads its own scrubbed record. launch_id only needs
    // to be unique across launches in the same output dir, so a
    // pid + wall-clock mix is sufficient (not a security token).
    let launch_id = {
        let pid = std::process::id() as u64;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mixed = pid.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(nanos) & 0xFFFF_FFFF_FFFF;
        format!("{mixed:012x}")
    };
    status_writer::init(session, launch_id, start_frame, program_args.load > 0);

    let info = git_info::get();
    info!(
        "git branch: {}",
        info.current_branch.unwrap_or("Unknown".to_string())
    );
    info!(
        "git hash: {}",
        info.head.last_commit_hash.unwrap_or("Unknown".to_string())
    );
    let mut scene = Scene::new(&program_args);
    let sim_args = scene.args();
    // Ahead of the first use of the device, which opens it.
    driver::launch::set_repeatable(sim_args.repeatable);

    if program_args.load > 0 {
        let mut param = builder::make_param(&sim_args);
        info!("Building the dataset of the scene...");
        let mut mesh = scene.make_mesh();
        let mut dataset = build_dataset(&program_args, &sim_args, &scene, &mesh);
        let mut authored_rest = plastic_state::PlasticState::authored(&dataset);
        // A checkpoint of after the stitches joined is of the joined scene.
        let path_joined = format!("{}/{}", program_args.output, ppf_cts_formats::files::JOINED);
        let mut joins: Vec<join::Joined> = Vec::new();
        if std::path::Path::new(&path_joined).disk_exists() {
            let holds = backend::Backend::vertices_of(program_args.load, &program_args.output);
            let records: Vec<join::Joined> = read(&read_gz(&path_joined));
            for record in records.into_iter().take_while(|record| record.join.count >= holds) {
                if record.join.new_of.len() != mesh.vertex.ncols() {
                    panic!(
                        "checkpoint {} cannot be resumed: its stitches were joined in a scene of {} vertices and this \
                         one has {}; run it from the start",
                        ppf_cts_formats::files::state_filename(program_args.load),
                        record.join.new_of.len(),
                        mesh.vertex.ncols()
                    );
                }
                info!("joining the {} stitches the checkpoint has joined", record.rows.len());
                let after = backend::JoinedScene::new(
                    &program_args, &sim_args, &mut scene, &mesh, &dataset, &authored_rest, &record,
                );
                (mesh, dataset, authored_rest) = (after.mesh, after.dataset, after.authored);
                joins.push(record);
            }
        }
        // The rest shape just built is the authored one. A scene whose rest
        // shape creeps writes it per frame, so overwrite those fields with the
        // frame being resumed (see `plastic_state`).
        let split_layout = std::path::Path::new(&format!(
            "{}/{}",
            program_args.output,
            ppf_cts_formats::files::CHECKPOINT_LAYOUT
        ))
        .disk_exists();
        let path_plastic = format!(
            "{}/{}",
            program_args.output,
            ppf_cts_formats::files::plastic_filename(program_args.load)
        );
        if std::path::Path::new(&path_plastic).disk_exists() {
            info!("Loading plastic rest shape from {path_plastic}...");
            let plastic: plastic_state::PlasticState = read(&read_gz(&path_plastic));
            plastic.apply(&mut dataset);
        } else if plastic_state::PlasticKinds::of(&dataset).any() {
            // Every checkpoint of a creeping scene carries its own rest shape.
            // Without this frame's copy it exists nowhere, and resuming would
            // silently run on the authored one. A directory with no layout
            // marker kept it in the dataset file, which is not read.
            let older = if split_layout {
                ""
            } else {
                " (the checkpoint was written by a solver that kept it in the dataset file)"
            };
            panic!(
                "checkpoint {} has no matching {}: the rest shape for this \
                 frame is not on disk, so it cannot be resumed{older}",
                ppf_cts_formats::files::state_filename(program_args.load),
                ppf_cts_formats::files::plastic_filename(program_args.load)
            );
        }
        info!("Loading backend state...");
        let mut backend =
            backend::Backend::load_state(program_args.load, &program_args.output, mesh);
        backend.authored_rest = Some(authored_rest);
        backend.joined = joins.iter().map(|j| j.join.clone()).reduce(|all, next| all.then(&next));
        backend.joins = joins;
        if backend.joined.is_some() && scene.joining().is_none() {
            // None is left to look at, so no step writes the report again.
            backend.write_join_report(&program_args, &scene, &Default::default());
        }
        let vertices = backend.mesh.vertex.ncols();
        if backend.state.curr_vertex.ncols() != vertices {
            panic!(
                "checkpoint {} holds {} vertices and the scene has {vertices}: it is of another \
                 scene, so it cannot be resumed; run it from the start",
                ppf_cts_formats::files::state_filename(program_args.load),
                backend.state.curr_vertex.ncols()
            );
        }
        // A solver that saved its mesh beside its checkpoints may have numbered
        // the vertices another way than this scene's build does. The counts
        // agree and the positions would land on the wrong vertices, unseen.
        let path_mesh = format!("{}/{}", program_args.output, ppf_cts_formats::files::MESHSET);
        if std::path::Path::new(&path_mesh).disk_exists() {
            let saved: mesh::MeshInfo = bincode::deserialize_from(read_gz(&path_mesh).as_slice())
                .unwrap_or_else(|e| panic!("{path_mesh} cannot be read: {e}; run the scene from the start"));
            if !scene.has_elements_of(&saved) {
                panic!(
                    "checkpoint {} cannot be resumed: its mesh is not the one of the scene as \
                     built now (an earlier version numbered the vertices differently, or the \
                     topology changed); run it from the start",
                    ppf_cts_formats::files::state_filename(program_args.load)
                );
            }
        }
        // THE FRICTION'S MEMORY, written beside every checkpoint of a scene in
        // which some pair can carry friction. A checkpoint of such a scene
        // without one cannot be resumed as it ran: every contact that was
        // sticking would restart from zero slip, so it is refused by name.
        let path_friction = format!(
            "{}/{}",
            program_args.output,
            ppf_cts_formats::files::friction_filename(program_args.load)
        );
        if std::path::Path::new(&path_friction).disk_exists() {
            info!("Loading friction memory from {path_friction}...");
            let memory: driver::friction_memory::FrictionMemoryState =
                read(&read_gz(&path_friction));
            if let Err(fatal) = memory.check(dataset.vertex.curr.size as usize) {
                panic!("{path_friction} cannot be resumed: {}", fatal.detail);
            }
            backend.friction_memory = Some(memory);
        } else if driver::scene_has_friction(&dataset) {
            panic!(
                "checkpoint {} has no matching {}: the scene carries friction, and where its \
                 contacts were sticking at this frame is not on disk (a checkpoint written \
                 before the solver kept that memory has none), so it cannot be resumed; run \
                 it from the start",
                ppf_cts_formats::files::state_filename(program_args.load),
                ppf_cts_formats::files::friction_filename(program_args.load)
            );
        }
        // THE ROTATIONAL RUN STATE (Cosserat frames and their history, grain
        // spin, PDRD running rotation), written beside every checkpoint of a
        // scene that carries any. A checkpoint of such a scene without it, or
        // with one sized for another scene, would restart each of them from its
        // authored value under a pose that has moved on, so it is refused by
        // name, here, before anything in the directory is discarded.
        let path_run = format!(
            "{}/{}",
            program_args.output,
            ppf_cts_formats::files::runstate_filename(program_args.load)
        );
        let run_kinds = driver::run_state::RunStateKinds::of_dataset(&dataset)
            .unwrap_or_else(|fatal| panic!("{path_run} cannot be resumed: {}", fatal.detail));
        if std::path::Path::new(&path_run).disk_exists() {
            info!("Loading run state from {path_run}...");
            let run: driver::run_state::RunState = read(&read_gz(&path_run));
            if let Err(fatal) = run.check(run_kinds) {
                panic!("{path_run} cannot be resumed: {}", fatal.detail);
            }
            backend.run_state = Some(run);
        } else if run_kinds.any() {
            panic!(
                "checkpoint {} has no matching {}: the scene carries {}, which a step reads \
                 from the step before it, and their state at this frame is not on disk (a \
                 checkpoint written before the solver kept it has none), so it cannot be \
                 resumed; run it from the start",
                ppf_cts_formats::files::state_filename(program_args.load),
                ppf_cts_formats::files::runstate_filename(program_args.load),
                run_kinds.describe()
            );
        }
        // THE TIMELINE-STATISTICS TRACKING, written beside every checkpoint
        // of a scene that records statistics; `Backend::run` takes it up once
        // the scene's statistics are loaded.
        let path_statstate = format!(
            "{}/{}",
            program_args.output,
            ppf_cts_formats::files::statstate_filename(program_args.load)
        );
        if std::path::Path::new(&path_statstate).disk_exists() {
            info!("Loading timeline-statistics tracking from {path_statstate}...");
            backend.statistics_tracking = Some(read(&read_gz(&path_statstate)));
        }
        // A CHECKPOINT OF A STEP THAT CROSSED SEVERAL FRAMES holds that step's
        // end pose under an earlier frame's number, so the later frames of the
        // step are written again before the first advance, which needs the
        // step's start time.
        let path_stepstart = format!(
            "{}/{}",
            program_args.output,
            ppf_cts_formats::files::stepstart_filename(program_args.load)
        );
        if std::path::Path::new(&path_stepstart).disk_exists() {
            backend.step_start = Some(read(&read_gz(&path_stepstart)));
        } else if backend::frames_owed(&backend.state, sim_args.fps) {
            panic!(
                "checkpoint {} holds the pose at {} s, past the next frame's time at {} fps, and \
                 has no {}, so the frames between cannot be written (the frame rate was changed \
                 since it was saved, or an earlier solver saved it); run the scene from the start",
                ppf_cts_formats::files::state_filename(program_args.load),
                backend.state.time,
                sim_args.fps,
                ppf_cts_formats::files::stepstart_filename(program_args.load)
            );
        }
        info!("Data loaded successfully");
        param.time = backend.state.time;
        param.time_f32 = param.time as f32;
        param.prev_dt = backend.state.prev_dt;
        builder::copy_to_dataset(
            &backend.state.curr_vertex,
            &backend.state.prev_vertex,
            &mut dataset,
        );
        run_through(&program_args, &sim_args, backend, dataset, param, scene);
    } else {
        info!("Initializing mesh...");
        let mut backend = backend::Backend::new(scene.make_mesh());
        let dataset = build_dataset(&program_args, &sim_args, &scene, &backend.mesh);
        backend.authored_rest = Some(plastic_state::PlasticState::authored(&dataset));

        let param = builder::make_param(&sim_args);
        run_through(&program_args, &sim_args, backend, dataset, param, scene);
    }
}

/// Run to the end, going on with the joined scene where stitches join.
fn run_through(
    program_args: &ProgramArgs,
    sim_args: &SimArgs,
    backend: backend::Backend,
    dataset: DataSet,
    param: ParamSet,
    scene: Scene,
) {
    let mut next = Some((backend, dataset, param, scene));
    while let Some((mut backend, dataset, param, scene)) = next {
        next = backend.run(program_args, sim_args, dataset, param, scene);
    }
}

/// The dataset of `scene` over `mesh`, as a run starts from it. A resume builds
/// it the same way and lays its checkpoint over it, so a parameter edited since
/// the run began is the one the resumed steps read.
fn build_dataset(
    program_args: &ProgramArgs,
    sim_args: &SimArgs,
    scene: &Scene,
    mesh: &MeshSet,
) -> DataSet {
    let face_area = builder::material_face_areas(mesh);
    let tet_volumes = triutils::tet_volumes(&mesh.vertex, &mesh.mesh.mesh.tet);

    info!("Building material properties...");
    let mut props = scene.make_props(mesh, &face_area, &tet_volumes);

    info!("Computing constraints and parameters...");
    let time = 0.0;
    // Standalone snapshot for the param summary, not a step: prev == time,
    // so every fix pin's step_delta is zero.
    let temp_constraint = scene.make_constraint(time, time);
    scene.export_param_summary(program_args, &props, &face_area, &tet_volumes);

    let mut total_rod_mass = 0.0;
    let mut total_area_mass = 0.0;
    let mut total_vol_mass = 0.0;

    for prop in props.face.iter() {
        total_area_mass += prop.mass;
    }

    info!("Building edge parameter map...");
    // Build edge param map for deduplication
    let mut edge_param_map: HashMap<EdgeParam, u32> = HashMap::new();
    for (i, param) in props.edge_params.iter().enumerate() {
        edge_param_map.insert(*param, i as u32);
    }

    info!("Processing edge properties...");
    // Process rod edges (sequential, small count)
    for i in 0..mesh.mesh.mesh.rod_count {
        let prop = props.edge[i];
        total_rod_mass += prop.mass;
    }

    // Process non-rod edges (parallelized)
    // Step 1: Parallel computation
    let rod_count = mesh.mesh.mesh.rod_count;
    let edge_count = mesh.mesh.mesh.edge.ncols();
    let non_rod_edge_data: Vec<(f32, EdgeParam)> = (rod_count..edge_count)
        .into_par_iter()
        .map(|i| {
            let rod = mesh.mesh.mesh.edge.column(i);
            let x0 = mesh.vertex.column(rod[0]);
            let x1 = mesh.vertex.column(rod[1]);
            let length = (x1 - x0).map(f32::from).norm();
            let param = builder::averaged_edge_param(
                &mesh.mesh.neighbor.edge.face[i],
                &props.face,
                &props.face_params,
                |j, _| face_area[j],
            );
            (length, param)
        })
        .collect();

    // Step 2: Sequential deduplication
    let animated_materials = props.animated_materials;
    for (length, param) in non_rod_edge_data {
        // Identity indices for an animated scene, matching every other
        // param table: the per-frame path rewrites these values, and a
        // deduplicated table would renumber underneath the param_index
        // stored on each EdgeProp below.
        let param_idx = if animated_materials {
            props.edge_params.push(param);
            (props.edge_params.len() - 1) as u32
        } else {
            *edge_param_map.entry(param).or_insert_with(|| {
                let new_idx = props.edge_params.len() as u32;
                props.edge_params.push(param);
                new_idx
            })
        };
        props.edge.push(EdgeProp {
            length,
            initial_length: length,
            mass: 0.0,
            fixed: false,
            param_index: param_idx,
            // Both `fixed` and this are derived in builder::build, which
            // runs after these face edges have been appended, so it sees
            // the full edge list.
            pin_allow_intersection: false,
        });
    }

    for prop in props.tet.iter() {
        total_vol_mass += prop.mass;
    }

    // Written over: a resume states the masses of the scene it now runs.
    ppf_cts_disk::write(
        format!("{}/data/total_mass.out", program_args.output).as_str(),
        format!("{total_rod_mass} {total_area_mass} {total_vol_mass}\n"),
    )
    .unwrap();
    let velocity = scene.get_initial_velocity();

    info!("Building dataset (this may take a while)...");
    let pdrd_data = builder::PdrdSceneData {
        body_rows: scene.pdrd_body_rows(),
        vert_index: scene.pdrd_vert_index(),
        vert_list: scene.pdrd_vert_list(),
        rest_centered: scene.pdrd_rest_centered(),
    };
    let lock_data = builder::LockSceneData {
        translation_axes: scene.translation_locks(),
        translation_modes: scene.translation_lock_modes(),
        rotation_axes: scene.rotation_locks(),
        rotation_modes: scene.rotation_lock_modes(),
        lock_group: scene.lock_groups(),
        vert_dmap: scene.vert_dmap(),
    };
    let cosserat_data = builder::CosseratSceneData {
        edge: scene.cosserat_edge(),
        tilt: scene.cosserat_tilt(),
    };
    let mut dataset = builder::build(
        sim_args,
        mesh,
        &velocity,
        &mut props,
        temp_constraint,
        pdrd_data,
        lock_data,
        cosserat_data,
        &scene.stitch_lines,
    );
    builder::apply_fold_lines(&mesh.mesh, &scene.fold_lines, dataset.prop.hinge.as_mut_slice());
    scene.angle_map.apply_constant(&mesh.mesh, dataset.prop.hinge.as_mut_slice());
    {
        let (vertex, ind, w) = scene.ties();
        dataset.tie_vertex = cvec::CVec::from(vertex);
        dataset.tie_ctrl = cvec::CVec::from(ind);
        dataset.tie_weight = cvec::CVec::from(w);
    }
    info!("Dataset built successfully");
    dataset
}

/// Remove a file the caller just saw. Already gone is the state asked for;
/// any other failure stops the run, since a leftover file past the resume
/// point is later read as a result of this run.
fn remove_existing(path: &str) {
    match ppf_cts_disk::remove_file(path) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => panic!("cannot remove {path}: {err}"),
    }
}

fn remove_old_files(dirpath: &str, prefix: &str, suffix: &str, keep_number: i32, max_frame: i32) {
    if keep_number <= 0 {
        return;
    }

    let mut n = 0;
    for i in 0..=max_frame {
        let path = format!("{dirpath}/{prefix}{i}{suffix}");
        if std::path::Path::new(&path).disk_exists() {
            n += 1;
        }
    }

    let mut i = 0;
    while n > keep_number {
        let filename = format!("{prefix}{i}{suffix}");
        let path = format!("{dirpath}/{filename}");
        if std::path::Path::new(&path).disk_exists() {
            info!("Removing {filename}...");
            remove_existing(&path);
            n -= 1;
        }
        i += 1;
        if i > max_frame {
            break;
        }
    }
}

/// The files written beside each `state_<N>.bin.gz`, that loading it needs.
const CHECKPOINT_COMPANIONS: [(&str, &str); 6] = [
    (ppf_cts_formats::files::PLASTIC_PREFIX, ppf_cts_formats::files::PLASTIC_SUFFIX),
    (ppf_cts_formats::files::FRICTION_PREFIX, ppf_cts_formats::files::FRICTION_SUFFIX),
    (ppf_cts_formats::files::RUNSTATE_PREFIX, ppf_cts_formats::files::RUNSTATE_SUFFIX),
    (ppf_cts_formats::files::STATSTATE_PREFIX, ppf_cts_formats::files::STATSTATE_SUFFIX),
    (ppf_cts_formats::files::STEPSTART_PREFIX, ppf_cts_formats::files::STEPSTART_SUFFIX),
    (ppf_cts_formats::files::FLUIDSTATE_PREFIX, ppf_cts_formats::files::FLUIDSTATE_SUFFIX),
];

/// The frames N of the files `<prefix>N<suffix>` in `dirpath`, N a run of
/// digits. A temporary (`.tmp`) name does not end in the suffix and is not
/// one. A folder that cannot be listed ends the run, as `prune_out_streams`
/// does: a prune that saw nothing would keep what it was to remove.
fn frames_on_disk(dirpath: &str, prefix: &str, suffix: &str) -> Vec<i32> {
    let entries = ppf_cts_disk::read_dir(dirpath)
        .unwrap_or_else(|e| panic!("cannot list {dirpath}: {e}"));
    let mut frames = Vec::new();
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| panic!("cannot list {dirpath}: {e}"));
        let name = entry.file_name();
        let Some(middle) = name.to_str().and_then(|s| s.strip_prefix(prefix)?.strip_suffix(suffix)) else {
            continue;
        };
        if middle.is_empty() || !middle.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        frames.push(middle.parse::<i32>().unwrap_or_else(|e| panic!("{dirpath}/{prefix}{middle}{suffix}: {e}")));
    }
    frames
}

/// Keep the newest `keep_number` checkpoints (all of them when it is not
/// positive): the older states go first, then every companion whose state is
/// not kept, those a save cut short before its state left among them. A
/// kept state therefore never loses a companion, and an interrupted prune
/// leaves companions without a state, which nothing lists or loads.
fn prune_checkpoints(dirpath: &str, keep_number: i32) {
    use ppf_cts_formats::files::{STATE_PREFIX, STATE_SUFFIX};
    let mut states = frames_on_disk(dirpath, STATE_PREFIX, STATE_SUFFIX);
    states.sort_unstable();
    if keep_number > 0 && states.len() > keep_number as usize {
        let old = states.len() - keep_number as usize;
        for n in states.drain(..old) {
            info!("Removing {STATE_PREFIX}{n}{STATE_SUFFIX}...");
            remove_existing(&format!("{dirpath}/{STATE_PREFIX}{n}{STATE_SUFFIX}"));
        }
    }
    for (prefix, suffix) in CHECKPOINT_COMPANIONS {
        for n in frames_on_disk(dirpath, prefix, suffix) {
            if !states.contains(&n) {
                info!("Removing {prefix}{n}{suffix}...");
                remove_existing(&format!("{dirpath}/{prefix}{n}{suffix}"));
            }
        }
    }
}

/// Remove every `<base>_<N>.<ext>` past the resume point. Listed, not counted
/// up from it: under `keep-verts` the frames on disk have gaps below them.
fn remove_files(dirpath: &str, base: &str, ext: &str, load: i32) {
    let (prefix, suffix) = (format!("{base}_"), format!(".{ext}"));
    for n in frames_on_disk(dirpath, &prefix, &suffix) {
        if n > load {
            remove_existing(&format!("{dirpath}/{prefix}{n}{suffix}"));
        }
    }
}

fn remove_files_in_dir(path: &str) -> std::io::Result<()> {
    {
        // The directory was made before the wipe, so a listing that fails,
        // or an entry that cannot be read, stops it rather than leaving
        // the previous run's files in place unseen.
        for entry in ppf_cts_disk::read_dir(path)? {
            let entry = entry?;
            // ``save_and_quit`` is a control sentinel the server may
            // write between launch and the solver's setup(). Wiping
            // it here would lose the save request and the solver
            // would run to completion. Preserve it. The server's
            // launch_solver already cleared stale sentinels before
            // spawning, so anything present now is fresh.
            //
            // ``hold_at_frame`` is preserved for the same reason: a
            // frontend asking to hold at an early frame writes it before
            // it launches, and a hold wiped here runs the whole scene.
            //
            // ``terminate_request`` is kept for the same reason: this run's
            // session scrub removed every earlier one when it took the
            // session, so one present now was written after, by a Terminate
            // between that and this wipe. Wiped, the stop left no durable
            // intent, and a restarted server read it as a crash.
            //
            // ``status.lock`` is this run's liveness lock, taken before the
            // wipe: removed, a solver starting next would take a new file's
            // lock beside this one. (The session's ``seal.lock`` is in the
            // directory above, which no wipe reaches.)
            if entry.file_name() == ppf_cts_formats::files::SAVE_AND_QUIT
                || entry.file_name() == ppf_cts_formats::files::HOLD_AT_FRAME
                || entry.file_name() == ppf_cts_formats::files::TERMINATE_REQUEST
                || entry.file_name() == ppf_cts_formats::files::STATUS_LOCK
            {
                continue;
            }
            let path = entry.path();
            if path.disk_is_file() {
                ppf_cts_disk::remove_file(path)?;
            } else if path.disk_is_dir() {
                ppf_cts_disk::remove_dir_all(path)?;
            }
        }
    }
    Ok(())
}

/// Read the simulation time recorded for `load` from
/// ``<output>/data/frame_to_time.out``. That stream is written as
/// ``{frame} {time}`` once per output frame (see
/// Backend::write_frame_outputs), so the row whose first column equals
/// `load` gives the sim time at the resume checkpoint. `None` when the file
/// is absent or has no row for `load`; an unreadable file or a row that does
/// not parse is an error naming it.
fn loaded_time_for_frame(output: &str, load: i32) -> Result<Option<f64>, String> {
    let path = format!("{output}/data/frame_to_time.out");
    let contents = match ppf_cts_disk::read_to_string(&path) {
        Ok(contents) => contents,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("cannot read {path}: {err}")),
    };
    for line in contents.lines() {
        let mut cols = line.split_whitespace();
        let (Some(frame), Some(time)) = (cols.next(), cols.next()) else {
            return Err(format!("{path}: {line:?} is not `<frame> <time>`"));
        };
        let frame: i32 = frame
            .parse()
            .map_err(|e| format!("{path}: frame {frame:?}: {e}"))?;
        if frame == load {
            return time
                .parse()
                .map(Some)
                .map_err(|e| format!("{path}: time {time:?}: {e}"));
        }
    }
    Ok(None)
}

/// On resume, drop rows that belong to frames the run is about to
/// resimulate from the ``<output>/data/*.out`` streams. All of these are
/// opened append-only (Rust-side time_per_frame/frame_to_time/clock and
/// the C++ SimpleLog metrics), so without this the frames after the
/// checkpoint would get duplicate keys, skewing the averaged-metric
/// readers in ppf-cts-core's session::log.
///
/// time_per_frame.out and frame_to_time.out are keyed by integer frame
/// index, so keep rows with ``frame <= load``. Every other stream is
/// keyed by sim time (the C++ SimpleLog writes ``{time} {value}``, and
/// clock.out matches), so keep rows with ``time <= loaded_time``. Lines
/// whose first column is not the expected numeric key are left in place
/// to avoid silently dropping data we don't understand. A stream that cannot
/// be read or rewritten, or a time-keyed stream with no checkpoint time to
/// prune it against, stops the run with the cause.
fn prune_out_streams(output: &str, load: i32) {
    let data_dir = format!("{output}/data");
    let loaded_time = loaded_time_for_frame(output, load).unwrap_or_else(|e| panic!("{e}"));
    let entries = ppf_cts_disk::read_dir(&data_dir)
        .unwrap_or_else(|e| panic!("cannot list {data_dir}: {e}"));
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| panic!("cannot list {data_dir}: {e}"));
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("out") {
            continue;
        }
        let name = match path.file_name().and_then(|n| n.to_str()) {
            Some(name) => name,
            None => continue,
        };
        let frame_keyed = ["time_per_frame.out", "frame_to_time.out", "stitch_gap.out", "stitch_gap_vertex.out"].contains(&name);
        // A time-keyed stream with no checkpoint time to prune it against
        // would keep the rows of the frames about to be simulated again.
        if !frame_keyed && loaded_time.is_none() {
            panic!(
                "{}: no `{load}` row in frame_to_time.out, so the checkpoint time to prune it against is unknown",
                path.display()
            );
        }
        let contents = ppf_cts_disk::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let mut kept = String::with_capacity(contents.len());
        for line in contents.lines() {
            let keep = match line.split_whitespace().next() {
                Some(first) if frame_keyed => match first.parse::<i32>() {
                    Ok(frame) => frame <= load,
                    Err(_) => true,
                },
                Some(first) => match first.parse::<f64>() {
                    Ok(time) => time <= loaded_time.unwrap(),
                    Err(_) => true,
                },
                None => true,
            };
            if keep {
                kept.push_str(line);
                kept.push('\n');
            }
        }
        ppf_cts_disk::write(&path, kept)
            .unwrap_or_else(|e| panic!("cannot rewrite {}: {e}", path.display()));
    }
}

/// Discard what a resumed run will write again: every frame, statistics record
/// and checkpoint past the resume point, and the stream rows after it.
///
/// ONLY ONCE THE RESUME CAN NO LONGER BE REFUSED. `Backend::run` calls it after
/// `initialize()` has accepted the resumed scene and the checkpoint's friction
/// memory and run state are installed, before the first step writes anything;
/// see `setup`.
pub(crate) fn discard_after_resume_point(program_args: &ProgramArgs) {
    remove_files(&program_args.output, "vert", "bin", program_args.load);
    remove_files(&program_args.output, "display_pin", "bin", program_args.load);
    remove_files(&program_args.output, "fluid", "bin", program_args.load);
    remove_files(&program_args.output, "fold", "bin", program_args.load);
    remove_files(
        &program_args.output,
        "statistics",
        "cbor",
        program_args.load,
    );
    // State checkpoints are sparse on disk: save_state writes
    // state_<N>.bin.gz only every auto_save frames, and
    // remove_old_files keeps just keep_states of them at the
    // highest indices. So the indices are scattered high values,
    // not contiguous from load+1. A contiguous break-on-gap scan
    // (like the vert one above) would stop at the first absent
    // index after the resume point and leave newer checkpoints
    // behind, which a later `--load -1` (resume from latest) would
    // then resolve to and jump past the frame the user branched
    // from. Enumerate the actual on-disk set and drop every index
    // newer than the resume frame instead of assuming contiguity.
    //
    // The per-frame rest shape, friction memory and run state are dropped in lockstep
    // with the checkpoint they belong to. Both sets are written at the same frames and pruned to
    // the same `keep_states` count, so letting one outlive the other would
    // desync the two budgets: an orphaned `plastic_<n>` above the resume
    // point pushes the retention pass into deleting the OLDEST plastic
    // file, whose `state_<n>` is still on disk, and resuming from that
    // frame would then fail on a rest shape that no longer exists.
    //
    // Each kind is enumerated on its own: a save cut short before its state
    // leaves companions with no state, which a scan of the states misses.
    let kinds = [(ppf_cts_formats::files::STATE_PREFIX, ppf_cts_formats::files::STATE_SUFFIX)]
        .into_iter()
        .chain(CHECKPOINT_COMPANIONS);
    for (prefix, suffix) in kinds {
        for n in frames_on_disk(&program_args.output, prefix, suffix) {
            if n > program_args.load {
                remove_existing(&format!("{}/{prefix}{n}{suffix}", program_args.output));
            }
        }
    }
    // The .out streams in output/data are append-only, so the resume
    // run would re-append rows for frames load+1.. that the original
    // run already recorded. Prune them to frames/time <= the
    // checkpoint so resumed frames don't produce duplicate keys.
    prune_out_streams(&program_args.output, program_args.load);
}

/// Take the session of `--output` for a run starting at `frame`
/// ([`status_writer::take`]), then prepare its output: the previous run's
/// completion markers removed, and for a fresh run (`--load 0`) the
/// directory wiped, keeping the liveness lock this run now holds. Refused,
/// the reason, and nothing of the session touched: a solver of the session
/// still running owns its frames, its record and its lock.
fn claim_output(program_args: &ProgramArgs, frame: i32) -> Result<status_writer::Session, String> {
    let session = status_writer::take(&program_args.output, frame)?;
    prepare_output(program_args).map_err(|e| format!("{e}; this run was not started"))?;
    Ok(session)
}

/// The output directory of a run that has taken its session: the earlier
/// run's completion markers removed, the directory wiped for a fresh run,
/// and `data/` made.
fn prepare_output(program_args: &ProgramArgs) -> Result<(), String> {
    // THE RUN'S COMPLETION MARKERS GO FIRST, before anything later can refuse
    // this launch. A marker left by the previous run in this directory would
    // otherwise survive a launch that panics before `Backend::run` reaches
    // its own removal, and a caller polling for it would read the refused
    // resume as finished. A run refused its session leaves them: they are
    // the session's owner's.
    for marker in [ppf_cts_formats::files::FINISHED, ppf_cts_formats::files::INITIALIZE_FINISH] {
        let path = std::path::Path::new(&program_args.output).join(marker);
        match ppf_cts_disk::remove_file(&path) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("cannot remove the stale {}: {err}", path.display())),
        }
    }
    if program_args.load == 0 {
        remove_files_in_dir(&program_args.output)
            .map_err(|e| format!("cannot wipe the output directory {}: {e}", program_args.output))?;
    }
    // ``output/data/`` holds the per-frame .out streams (total_mass,
    // time_per_frame, frame_to_time, ...). Nothing else creates it,
    // so a fresh run on a clean output dir hits NotFound when the
    // first writeln! fires. Make sure the dir exists up-front.
    let data_dir = format!("{}/data", program_args.output);
    ppf_cts_disk::create_dir_all(&data_dir).map_err(|e| format!("cannot make {data_dir}: {e}"))?;
    Ok(())
}

fn setup(program_args: &ProgramArgs) {
    // A RESUME DISCARDS NOTHING HERE. What lies past the resume point (the
    // frames, the newer checkpoints, the stream rows) is the previous run's
    // only copy of its results, and a resume can still be refused after this:
    // a checkpoint missing a file its scene needs, a scene `initialize()`
    // declines. So the discard waits until every refusal has had its chance
    // (`discard_after_resume_point`, called by `Backend::run` once the resumed
    // scene is initialized and its checkpoint installed), and a refused resume
    // leaves the directory as it found it.
    // The output directory was prepared by `claim_output`, under the
    // session this run took.
    // The server's launch_solver removes any stale ``save_and_quit``
    // sentinel before spawning this process, so anything present here
    // was written between spawn and setup() and reflects the user's
    // intent. Don't preemptively delete it: the run() loop will pick
    // it up on the first iteration and call save_state.

    // TWO WRITERS SHARE THIS STDOUT STREAM, AND ONLY ONE OF THEM IS TIMESTAMPED.
    // This pattern prefixes every `::log::` record, which is the whole of the
    // solver's Rust-side output. The other writer is `driver::log`, which
    // prints with
    // `println!` and no prefix at all: the mark lines (`* iter: 199`), the
    // phase lines (`> linsolve...7 msec`) and the section brackets
    // (`====== advance ======`). A solve's transcript therefore carries
    // `===== advance: 28 msec =====` bare and
    // `[2026-09-08 07:26:36] GPU SM Clock: 2520 MHz` prefixed one line later.
    //
    // So the missing prefix on those lines is the specification rather than an
    // oversight, and routing them through `info!` to make the stream uniform
    // would restore the prefix and change what every reader of this log sees:
    // the frontend's `>>> Log:` tail, the addon's log panel and a person
    // watching a solve. Those lines are a host contract, not free-form output.
    //
    // Interleaving is exact and needs no coordination. log4rs's
    // `ConsoleAppender` writes through `io::stdout()` whenever stdout is not a
    // tty, which is the shipped case (the solver's stdout is redirected into
    // `session/stdout.log`), so it shares the handle and the lock `println!`
    // uses. On a tty it writes to fd 1 directly, but it flushes per record and
    // `println!` flushes per line, so neither writer leaves a partial line
    // outstanding across the other.
    // THE LEVEL IS READ FROM `RUST_LOG`, AND WITHOUT THAT A DEMOTION IS A
    // DELETION. Diagnostics that carry more than a shipped transcript needs sit
    // at `debug!`, so the default stream stays the one the addon's log panel
    // and the frontend's tail were written against. That is only a demotion if
    // something can still ask for them: with the level hardcoded at `Info` the
    // `debug!` call is unreachable in the shipped binary, and the fixtures that
    // assert on those lines fail with no way to switch them back on.
    fn level_from_environment() -> LevelFilter {
        // An unparseable value is reported rather than silently ignored: a
        // typo in `RUST_LOG` that quietly gave the default would be read as
        // the diagnostic having gone missing.
        match crate::env_options::rust_log() {
            Ok(text) => match text.trim().parse::<LevelFilter>() {
                Ok(level) => level,
                Err(_) => {
                    eprintln!(
                        "solver: RUST_LOG={text:?} is not a log level; \
                         using info. Valid: error, warn, info, debug, trace."
                    );
                    LevelFilter::Info
                }
            },
            Err(_) => LevelFilter::Info,
        }
    }

    let pattern = "[{d(%Y-%m-%d %H:%M:%S)}] {m}{n}";
    let stdout = ConsoleAppender::builder()
        .encoder(Box::new(PatternEncoder::new(pattern)))
        .build();
    let config = Config::builder()
        .appender(Appender::builder().build("stdout", Box::new(stdout)))
        .build(Root::builder().appender("stdout").build(level_from_environment()))
        .unwrap();

    log4rs::init_config(config).unwrap();

    info!("{}", std::env::args().collect::<Vec<_>>().join(" "));
    let data_dir = CString::new(format!("{}/data", program_args.output)).unwrap();
    unsafe {
        set_log_path(data_dir.as_ptr());
    }
}

fn decompress_from_gz(compressed_data: Vec<u8>, path: &str) -> Vec<u8> {
    let mut decoder = GzDecoder::new(compressed_data.as_slice());
    let mut decompressed_data = Vec::new();
    if let Err(e) = decoder.read_to_end(&mut decompressed_data) {
        panic!(
            "Failed to decompress '{path}': {e}. The file is likely truncated \
             or corrupt, for example an auto-save that was interrupted or an \
             incomplete file transfer. Resuming from this checkpoint is not \
             possible; re-run the simulation or resume from a valid checkpoint."
        );
    }
    decompressed_data
}

/// 64 KiB I/O write buffer.
const IO_BUF_CAPACITY: usize = 64 * 1024;

/// The block the serialized bytes of a checkpoint are gathered into before
/// they are compressed.
const SAVE_BLOCK: usize = 1 << 20;

/// Streams serialization directly to a gzip-compressed file without buffering entire data in RAM.
///
/// The bytes are written to a temporary sibling file and then atomically
/// renamed into `path`. A process killed mid-write (e.g. an interrupted
/// auto-save) therefore leaves either the previous valid file or the fully
/// written new one, never a truncated gzip that fails to decompress on resume
/// with `UnexpectedEof`. The temp file is fsynced before the rename so a crash
/// right after the rename cannot expose partially flushed contents.
fn save<T: serde::Serialize>(obj: &T, path: &str) {
    let tmp_path = format!("{}.tmp.{}", path, std::process::id());
    {
        let file = ppf_cts_disk::File::create(&tmp_path).unwrap();
        let buf_writer = std::io::BufWriter::with_capacity(IO_BUF_CAPACITY, file);
        let mut encoder = GzEncoder::new(buf_writer, Compression::default());
        // THE SERIALIZED BYTES ARE GATHERED INTO BLOCKS BEFORE THEY REACH THE
        // COMPRESSOR. bincode writes one field at a time, so an array of
        // floats arrives four bytes a call, and each call is a trip into the
        // deflate stream. The compressor sees the same bytes in the same
        // order either way, so the file decompresses to the same checkpoint
        // (`a_gathered_save_holds_the_bytes_an_ungathered_one_does`); the
        // compressed bytes themselves differ by a few. Measured on
        // large-animals (L40S host): a 235 MB file 98.4 s -> 32.6 s, a 32 s one
        // to 15.1 s, a state checkpoint 0.96 s -> 0.34 s.
        serialize_gathered(&mut encoder, obj);
        let buf_writer = encoder.finish().unwrap();
        let file = buf_writer.into_inner().unwrap();
        file.sync_all().unwrap();
    }
    ppf_cts_disk::rename(&tmp_path, path).unwrap();
}

/// bincode's bytes for `obj`, handed to `sink` in blocks of [`SAVE_BLOCK`].
fn serialize_gathered<W: Write, T: serde::Serialize>(sink: &mut W, obj: &T) {
    let mut gathered = std::io::BufWriter::with_capacity(SAVE_BLOCK, sink);
    bincode::serialize_into(&mut gathered, obj).unwrap();
    gathered.flush().unwrap();
}

#[cfg(test)]
mod save_tests {
    use super::*;

    /// A record shaped like a checkpoint: scalars between long float and index
    /// arrays, long enough to span several blocks.
    #[derive(serde::Serialize)]
    struct Sample {
        frame: i32,
        time: f64,
        positions: Vec<f32>,
        indices: Vec<u32>,
        tail: (u8, f32),
    }

    fn sample() -> Sample {
        let count = 3 * SAVE_BLOCK / 4 + 17;
        let mut state = 0x9E37_79B9u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        Sample {
            frame: 42,
            time: 1.25,
            positions: (0..count).map(|_| (next() as f32) * 1.0e-6).collect(),
            indices: (0..count / 2).map(|_| next()).collect(),
            tail: (7, -0.5),
        }
    }

    /// The gathered writer must not change what a checkpoint holds: its
    /// compressed stream decompresses to bincode's own bytes, as the
    /// field-by-field writer's does. The two STREAMS are not the same bytes
    /// (deflate cuts its blocks by how the input arrives), which is why the
    /// comparison is made after decompression.
    #[test]
    fn a_gathered_save_holds_the_bytes_an_ungathered_one_does() {
        let obj = sample();
        let plain = bincode::serialize(&obj).unwrap();
        assert!(plain.len() > 4 * SAVE_BLOCK, "the sample does not span several blocks");

        let mut gathered = GzEncoder::new(Vec::new(), Compression::default());
        serialize_gathered(&mut gathered, &obj);
        let gathered = gathered.finish().unwrap();

        let mut ungathered = GzEncoder::new(Vec::new(), Compression::default());
        bincode::serialize_into(&mut ungathered, &obj).unwrap();
        let ungathered = ungathered.finish().unwrap();

        assert_eq!(decompress_from_gz(gathered, "gathered"), plain);
        assert_eq!(decompress_from_gz(ungathered, "ungathered"), plain);
    }
}

fn read_gz(path: &str) -> Vec<u8> {
    let bytes = ppf_cts_disk::read(path).unwrap_or_else(|e| panic!("Failed to read '{path}': {e}"));
    decompress_from_gz(bytes, path)
}

fn read<'de, T: serde::Deserialize<'de>>(data: &'de [u8]) -> T {
    // bincode is POSITIONAL: it records no field names and honors no
    // `serde(default)`, so a checkpoint written by a build whose structs have
    // since gained a field cannot be read back, and the failure arrives here
    // as an opaque complaint about trailing bytes or an implausible length.
    // Name the likely cause instead. The dataset is write-once per session
    // (see the checkpoint layout notes), so there is no self-healing path and
    // the answer is always to rebuild the scene rather than to retry.
    let type_name = std::any::type_name::<T>();
    bincode::deserialize(data).unwrap_or_else(|e| {
        panic!(
            "Failed to deserialize a checkpoint of type {type_name}: {e}.\n\
             This usually means it was written by a build with a different \
             in-memory layout for {type_name}, which bincode cannot migrate. \
             Run the scene from the start; an existing checkpoint cannot \
             be upgraded in place."
        )
    })
}

/// A test build compiled for speed still has what a debug build checks.
#[cfg(all(test, debug_assertions))]
mod checks_of_a_test_build {
    use std::hint::black_box;

    #[test]
    #[should_panic(expected = "a debug assertion")]
    fn debug_assertions_are_on() {
        debug_assert!(black_box(false), "a debug assertion");
    }

    #[test]
    #[should_panic(expected = "attempt to add with overflow")]
    fn overflow_checks_are_on() {
        black_box(black_box(u32::MAX) + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::{discard_after_resume_point, prune_checkpoints, prune_out_streams};
    use std::collections::HashSet;

    // The wipe of a fresh run keeps the control files written for it between
    // its launch and the wipe, and removes every other file.
    #[test]
    fn a_fresh_runs_wipe_keeps_the_requests_written_for_it() {
        use ppf_cts_disk::PathExt as _;
        use ppf_cts_formats::files;
        let root = tempfile::tempdir().unwrap();
        let out = root.path().join("output");
        ppf_cts_disk::create_dir_all(&out).unwrap();
        let kept = [files::SAVE_AND_QUIT, files::HOLD_AT_FRAME, files::TERMINATE_REQUEST];
        for name in kept {
            ppf_cts_disk::write(out.join(name), "1").unwrap();
        }
        let gone = out.join("vert_3.bin");
        ppf_cts_disk::write(&gone, b"frame").unwrap();
        super::remove_files_in_dir(&out.to_string_lossy()).unwrap();
        for name in kept {
            assert!(out.join(name).disk_exists(), "{name} was wiped");
        }
        assert!(!gone.disk_exists());
    }

    // A resume removes the frames past its point also over the gap that
    // keep-verts leaves below the ones it kept.
    #[test]
    fn a_resume_removes_outputs_past_a_gap() {
        use ppf_cts_disk::PathExt as _;
        let root = tempfile::tempdir().unwrap();
        for n in [10, 99, 100] {
            ppf_cts_disk::write(root.path().join(format!("vert_{n}.bin")), b"frame").unwrap();
        }
        super::remove_files(&root.path().to_string_lossy(), "vert", "bin", 10);
        assert!(root.path().join("vert_10.bin").disk_exists());
        assert!(!root.path().join("vert_99.bin").disk_exists());
        assert!(!root.path().join("vert_100.bin").disk_exists());
    }

    // A fresh run (`--load 0`) started while a live solver of its session
    // runs: refused, and the live run's frames, record, completion marker and
    // lock are as they were. Before, the fresh run's wipe came first: it
    // removed them all, the lock file with them, and the run then took a new
    // lock file's lock and ran beside the live one.
    #[test]
    fn a_fresh_run_beside_a_live_one_is_refused_and_deletes_nothing() {
        use ppf_cts_disk::PathExt as _;
        use ppf_cts_formats::{files, status};
        let root = tempfile::tempdir().unwrap();
        let out = root.path().join("session").join("output");
        ppf_cts_disk::create_dir_all(out.join("data")).unwrap();
        let live = status::lock::acquire(&out).unwrap();
        let frame = out.join("vert_3.bin");
        ppf_cts_disk::write(&frame, b"frame").unwrap();
        ppf_cts_disk::write(out.join("data").join("time_per_frame.out"), "1 2\n").unwrap();
        ppf_cts_disk::write(out.join(files::INITIALIZE_FINISH), b"").unwrap();
        let rec = status::RunStatus {
            phase: status::Phase::Running,
            frame: 3,
            sim_time: 0.1,
            resumable: false,
            outcome: None,
            seq: 4,
            pid: std::process::id(),
            launch_id: "live00000000".into(),
            start_frame: Some(0),
            parent_launch_id: String::new(),
        };
        status::write_progress(&out, &rec).unwrap();
        let args = crate::args::ProgramArgs { path: String::new(), output: out.to_str().unwrap().into(), load: 0 };
        let refused = super::claim_output(&args, 0).map(|_| ()).unwrap_err();
        assert!(refused.contains("another solver of this session is running"), "{refused}");
        assert!(frame.disk_exists(), "the live run's frame was deleted");
        assert!(out.join("data").join("time_per_frame.out").disk_exists(), "the live run's streams were deleted");
        assert!(out.join(files::INITIALIZE_FINISH).disk_exists(), "the live run's marker was deleted");
        assert_eq!(status::read(&out).unwrap().unwrap(), rec, "the live run's record changed");
        assert!(out.join(files::STATUS_LOCK).disk_exists(), "the live run's lock file was deleted");
        assert!(status::lock::is_held_by_other(&out).unwrap(), "the session's lock is not held");
        drop(live);
        // The live run gone, the fresh run takes the session, wipes the
        // previous run's files and keeps the lock it holds.
        let session = super::claim_output(&args, 0).unwrap();
        assert!(!frame.disk_exists(), "the fresh run kept an earlier frame");
        assert!(out.join(files::STATUS_LOCK).disk_exists(), "the wipe removed the lock this run holds");
        assert!(status::lock::is_held_by_other(&out).unwrap(), "the fresh run does not hold the lock");
        drop(session);
    }

    fn write_stream(data_dir: &std::path::Path, name: &str, body: &str) {
        ppf_cts_disk::write(data_dir.join(name), body).unwrap();
    }

    #[test]
    fn prune_out_streams_drops_resimulated_frames() {
        let output = ppf_cts_disk::temp_dir().join(format!(
            "ppf_cts_prune_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = output.join("data");
        ppf_cts_disk::create_dir_all(&data_dir).unwrap();

        let load = 3;
        // frame_to_time maps frame -> sim time; the row for `load` sets the
        // sim-time threshold the time-keyed streams are pruned against.
        write_stream(
            &data_dir,
            "frame_to_time.out",
            "0 0\n1 0.04\n2 0.08\n3 0.12\n4 0.16\n5 0.2\n",
        );
        write_stream(
            &data_dir,
            "time_per_frame.out",
            "0 10\n1 11\n2 12\n3 13\n4 14\n5 15\n",
        );
        // clock.out (and the C++ SimpleLog streams) are keyed by sim time.
        write_stream(
            &data_dir,
            "clock.out",
            "0.000000 1500\n0.040000 1500\n0.080000 1500\n0.120000 1500\n0.160000 1400\n",
        );
        write_stream(
            &data_dir,
            "advance.total_mass.out",
            "0.000000 12.5\n0.080000 12.5\n0.120000 12.5\n0.200000 12.5\n",
        );

        prune_out_streams(output.to_str().unwrap(), load);

        // Frame-keyed streams keep only frame <= load with no duplicate keys.
        for name in ["frame_to_time.out", "time_per_frame.out"] {
            let contents = ppf_cts_disk::read_to_string(data_dir.join(name)).unwrap();
            let mut seen = HashSet::new();
            for line in contents.lines() {
                let frame: i32 = line.split_whitespace().next().unwrap().parse().unwrap();
                assert!(
                    frame <= load,
                    "{name}: frame {frame} > load {load} survived"
                );
                assert!(seen.insert(frame), "{name}: duplicate frame {frame}");
            }
            assert_eq!(seen.len(), (load + 1) as usize, "{name}: wrong row count");
        }

        // Time-keyed streams keep only rows up to the checkpoint sim time.
        for name in ["clock.out", "advance.total_mass.out"] {
            let contents = ppf_cts_disk::read_to_string(data_dir.join(name)).unwrap();
            let mut seen: HashSet<u64> = HashSet::new();
            for line in contents.lines() {
                let time: f64 = line.split_whitespace().next().unwrap().parse().unwrap();
                assert!(
                    time <= 0.12 + 1e-9,
                    "{name}: time {time} > loaded time survived"
                );
                assert!(seen.insert(time.to_bits()), "{name}: duplicate time {time}");
            }
        }

        ppf_cts_disk::remove_dir_all(&output).unwrap_or(());
    }

    fn scratch_output(tag: &str) -> std::path::PathBuf {
        let output = ppf_cts_disk::temp_dir().join(format!(
            "ppf_cts_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        ppf_cts_disk::create_dir_all(output.join("data")).unwrap();
        output
    }

    #[test]
    fn loaded_time_names_a_malformed_row_and_an_unreadable_file() {
        let output = scratch_output("loaded_time");
        let out = output.to_str().unwrap();
        assert_eq!(super::loaded_time_for_frame(out, 1), Ok(None));
        write_stream(&output.join("data"), "frame_to_time.out", "0 0\n1 0.04\n");
        assert_eq!(super::loaded_time_for_frame(out, 1), Ok(Some(0.04)));
        assert_eq!(super::loaded_time_for_frame(out, 5), Ok(None));
        write_stream(&output.join("data"), "frame_to_time.out", "0 0\nx 0.04\n");
        assert!(super::loaded_time_for_frame(out, 1).is_err());
        write_stream(&output.join("data"), "frame_to_time.out", "0 0\n1\n");
        assert!(super::loaded_time_for_frame(out, 1).is_err());
        ppf_cts_disk::remove_dir_all(&output).unwrap_or(());
    }

    #[test]
    #[should_panic(expected = "cannot read")]
    fn prune_out_streams_stops_on_an_unreadable_stream() {
        let output = scratch_output("prune_unreadable");
        write_stream(&output.join("data"), "frame_to_time.out", "0 0\n1 0.04\n");
        // A directory where a stream should be: the read fails.
        ppf_cts_disk::create_dir_all(output.join("data/clock.out")).unwrap();
        super::prune_out_streams(output.to_str().unwrap(), 1);
    }

    #[test]
    #[should_panic(expected = "checkpoint time")]
    fn prune_out_streams_stops_without_a_checkpoint_time() {
        let output = scratch_output("prune_no_time");
        write_stream(&output.join("data"), "clock.out", "0.0 1500\n");
        super::prune_out_streams(output.to_str().unwrap(), 1);
    }

    #[test]
    #[should_panic(expected = "cannot remove")]
    fn remove_existing_stops_on_a_failed_removal() {
        let output = scratch_output("remove_existing");
        let dir = output.join("data/vert_1.bin");
        ppf_cts_disk::create_dir_all(&dir).unwrap();
        super::remove_existing(dir.to_str().unwrap());
    }

    #[test]
    fn remove_existing_accepts_an_already_gone_file() {
        let output = scratch_output("remove_gone");
        super::remove_existing(output.join("data/vert_9.bin").to_str().unwrap());
    }

    #[test]
    fn save_round_trips_and_leaves_no_temp_file() {
        let dir = ppf_cts_disk::temp_dir().join(format!(
            "ppf_cts_save_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        ppf_cts_disk::create_dir_all(&dir).unwrap();
        let path = dir.join("dataset.bin.gz");
        let path_str = path.to_str().unwrap();

        let original: Vec<u64> = (0..10_000u64).collect();
        super::save(&original, path_str);

        // The atomically renamed file decompresses and deserializes cleanly,
        // and no `.tmp.<pid>` sibling is left behind after a successful save.
        let loaded: Vec<u64> = super::read(&super::read_gz(path_str));
        assert_eq!(loaded, original);
        let temp_left = ppf_cts_disk::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
        assert!(!temp_left, "temp file was not renamed away");

        // A pre-existing truncated file must not block a fresh valid save.
        ppf_cts_disk::write(&path, b"\x1f\x8b\x08not a complete gzip stream").unwrap();
        super::save(&original, path_str);
        let reloaded: Vec<u64> = super::read(&super::read_gz(path_str));
        assert_eq!(reloaded, original);

        ppf_cts_disk::remove_dir_all(&dir).unwrap_or(());
    }

    // A save is cut short after its companions, before its state (a
    // Terminate): the listed checkpoints keep every companion, and the
    // orphans neither survive a resume nor push a later save's prune into a
    // listed checkpoint's companions.
    #[test]
    fn a_save_cut_short_costs_no_listed_checkpoint_its_companions() {
        use ppf_cts_formats::files::*;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().to_str().unwrap().to_string();
        // A resume prunes the output's data streams too; this run wrote none.
        ppf_cts_disk::create_dir_all(format!("{out}/data")).unwrap();
        let names = |n: i32| [state_filename(n), plastic_filename(n), friction_filename(n),
                              runstate_filename(n), statstate_filename(n), stepstart_filename(n),
                              fluidstate_filename(n)];
        let write = |n: i32, with_state: bool| {
            for name in names(n).iter().skip(if with_state { 0 } else { 1 }) {
                ppf_cts_disk::write(format!("{out}/{name}"), b"x").unwrap();
            }
        };
        let has = |name: &str| ppf_cts_disk::exists(format!("{out}/{name}"));
        let complete = |n: i32| names(n).iter().all(|f| has(f));
        let none = |n: i32| names(n).iter().all(|f| !has(f));
        write(10, true);
        prune_checkpoints(&out, 2);
        write(20, true);
        prune_checkpoints(&out, 2);
        // The save at 30 is cut short: its companions, and no state.
        write(30, false);
        assert!(complete(10) && complete(20), "a listed checkpoint lost a companion");
        // Resume from 20: the orphans above it go with the discard.
        let args = crate::args::ProgramArgs { path: String::new(), output: out.clone(), load: 20 };
        discard_after_resume_point(&args);
        assert!(none(30), "an orphan of the cut-short save survived the resume");
        write(25, true);
        prune_checkpoints(&out, 2);
        write(35, true);
        prune_checkpoints(&out, 2);
        assert!(complete(25) && complete(35), "a kept checkpoint lost a companion");
        assert!(none(10) && none(20));
        // An orphan left anyway is removed by the next prune.
        write(40, false);
        write(45, true);
        prune_checkpoints(&out, 2);
        assert!(none(40) && complete(45) && complete(35) && none(25));
    }
}
