// Agent and application boundaries
pub mod cli;
pub mod error;
pub use error::Error;
pub mod inspect;
pub mod json;
pub mod kernel;
pub mod mcp;

// Coordinate conventions, shared linear algebra and image codecs
pub mod codec;
mod command_spec;
pub mod geom;
pub mod image;
pub mod imgsize;
pub mod linalg;
mod reliability;
pub mod scheduler;
mod shutter;
pub mod video;

// Constrained metrology and experimental design
pub mod connect;
pub mod edge_pair;
pub mod guide;
pub mod look;
pub mod measure;
pub mod motion;
pub mod points;
pub mod priors;
pub mod problem;
pub mod proof;
pub mod scene;
pub mod snap;
pub mod solve;

// Automatic reconstruction and acceleration
pub mod auto;
pub mod auto_types;
pub mod ba;
pub mod dense;
pub mod features;
pub mod fusion;
pub mod gpu;
pub mod graph;
pub mod hull;
pub mod ingest;
pub mod orient;
pub mod photo;
pub mod sfm;
pub mod splat;

// Geometry, interchange and inspection
pub mod blueprint;
pub mod cad;
pub mod edge_cad;
pub mod geomap;
pub mod mesh;
pub mod mesh_io;
pub mod mesh_simplify;
mod ply;
pub mod query;
pub mod render;
pub mod report;
pub mod tiles;

// Evaluation and independent oracles
pub mod bench;
pub mod eval;
