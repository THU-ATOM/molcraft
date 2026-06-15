"""
MolCRAFT Preprocessing and Generation Script

This script runs inside a Docker container and performs the following tasks:
1. Load raw data from serialized file (containing protein and ligand paths specified in entry field)
2. Prepare protein and ligand files for each input
3. Call train_bfn.py to generate molecules
4. Organize output results

Environment requirements:
- rdkit, pytorch_lightning, torch_geometric
"""
import argparse
import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

# Downgrade RDKit to 2024.03.2 to avoid RecursionError in SanitizeMol
try:
    import rdkit
    current_version = rdkit.__version__
    if current_version != "2024.03.2":
        print(f"Current RDKit version: {current_version}, downgrading to 2024.03.2...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-q", "rdkit==2024.03.2"],
                      check=True, timeout=60)
        print("RDKit downgraded successfully. Please restart the script.")
        sys.exit(0)
except Exception as e:
    print(f"Warning: Failed to check/downgrade RDKit: {e}")

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("molcraft.preprocess")


def load_raw_data(input_file):
    """Load raw input data"""
    with open(input_file, 'rb') as f:
        raw_data_list = pickle.load(f)
    logger.info(f"Loaded {len(raw_data_list)} samples from {input_file}")
    return raw_data_list


def prepare_input_paths(raw_data_list, dataset_dir):
    """
    Extract protein and ligand paths from entry field

    Args:
        raw_data_list: Raw data list, each element contains {'name', 'entry', 'protein', 'ligand'}
                      entry is a tuple (protein_rel_path, ligand_rel_path)
        dataset_dir: Dataset directory path (e.g., /data/crossdocked/crossdocked_test)

    Returns:
        prepared_inputs: List, each element is {'name', 'protein_path', 'ligand_path', 'structure_id'}
    """
    dataset_dir = Path(dataset_dir)
    prepared_inputs = []

    for idx, raw_sample in enumerate(raw_data_list):
        name = raw_sample.get('name', f'sample_{idx}')
        entry = raw_sample.get('entry', [])

        if not entry or len(entry) < 2:
            logger.warning(f"Sample {idx} ({name}) has invalid entry: {entry}")
            continue

        # entry[0] is protein relative path, entry[1] is ligand relative path
        # Example: ('BSD_ASPTE_1_130_0/2z3h_A_rec_1wn6_bst_lig_tt_docked_3_pocket10.pdb',
        #           'BSD_ASPTE_1_130_0/2z3h_A_rec_1wn6_bst_lig_tt_docked_3.sdf')
        protein_rel_path = entry[0]
        ligand_rel_path = entry[1]

        # Build full paths
        protein_path = dataset_dir / protein_rel_path
        ligand_path = dataset_dir / ligand_rel_path

        # Extract structure ID (for matching output files later)
        structure_id = Path(protein_rel_path).stem  # Remove .pdb extension

        # Verify files exist
        if not protein_path.exists():
            logger.warning(f"Protein file not found: {protein_path}")
            continue
        if not ligand_path.exists():
            logger.warning(f"Ligand file not found: {ligand_path}")
            continue

        prepared_inputs.append({
            'name': name,
            'protein_path': str(protein_path),
            'ligand_path': str(ligand_path),
            'structure_id': structure_id,
        })

        logger.info(f"[{idx}] {name}")
        logger.info(f"  Protein: {protein_path}")
        logger.info(f"  Ligand:  {ligand_path}")

    return prepared_inputs


def run_generation_for_single_input(
    protein_path, ligand_path, output_dir, checkpoint_path,
    config_path, sampling_config, molcraft_dir
):
    """
    Run MolCRAFT generation for a single input

    Args:
        protein_path: Protein PDB file path
        ligand_path: Reference ligand SDF file path
        output_dir: Output directory
        checkpoint_path: Checkpoint path
        config_path: Config file path
        sampling_config: Sampling configuration dictionary
        molcraft_dir: MolCRAFT code directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build command - run in /tmp directory to avoid permission issues
    # train_bfn.py creates ./logs directory, so need to run in writable directory
    cmd = [
        'bash', '-c',
        f'cd /tmp && python -u {molcraft_dir / "train_bfn.py"} '
        f'--config_file {config_path} '
        f'--test_only '
        f'--no_wandb '
        f'--ckpt_path {checkpoint_path} '
        f'--protein_path {protein_path} '
        f'--ligand_path {ligand_path} '
        f'--output_dir {output_dir} '
        f'--num_samples {sampling_config.get("num_samples", 10)} '
        f'--sample_steps {sampling_config.get("sample_steps", 100)} '
        f'--sample_num_atoms {sampling_config.get("sample_num_atoms", "ref")} '
        f'--beta1 {sampling_config.get("beta1", 1.5)} '
        f'--sigma1_coord {sampling_config.get("sigma1_coord", 0.03)} '
        f'--sampling_strategy {sampling_config.get("sampling_strategy", "end_back_pmf")} '
        f'--seed {sampling_config.get("seed", 1234)}'
    ]

    logger.info("Running command: cd /tmp && python train_bfn.py ...")

    # Run command with real-time output to stdout/stderr
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # Merge stderr to stdout
        text=True,
        bufsize=1,  # Line buffering
        universal_newlines=True
    )

    # Read and output in real-time
    for line in process.stdout:
        print(line, end='', flush=True)

    # Wait for process to finish
    return_code = process.wait()

    if return_code != 0:
        logger.error(f"Generation failed with return code {return_code}")
        raise RuntimeError(f"MolCRAFT generation failed with return code {return_code}")

    logger.info("Generation completed successfully")

    return output_dir


def organize_outputs(temp_output_dir, final_output_dir, prepared_inputs):
    """
    Organize output files to final directory, organized by structure_id

    Args:
        temp_output_dir: Temporary output directory generated by train_bfn.py
        final_output_dir: Final output directory
        prepared_inputs: List of prepared inputs
    """
    temp_output_dir = Path(temp_output_dir)
    final_output_dir = Path(final_output_dir)
    final_output_dir.mkdir(parents=True, exist_ok=True)

    # train_bfn.py saves output to test_outputs_dir
    # Try to find generated SDF files in multiple possible locations
    search_dirs = [
        temp_output_dir,
        temp_output_dir.parent,  # Parent directory
        Path('/run/temp_output'),  # Root temp_output directory
        Path('/tmp'),  # /tmp directory (since we run there)
    ]

    sdf_files = []
    for search_dir in search_dirs:
        if search_dir.exists():
            found_files = list(search_dir.rglob("*.sdf"))
            if found_files:
                logger.info(f"Found {len(found_files)} SDF files in {search_dir}")
                sdf_files.extend(found_files)

    if not sdf_files:
        logger.warning("No SDF files found in any search directory")
        logger.info(f"Searched directories: {[str(d) for d in search_dirs if d.exists()]}")
        return

    logger.info(f"Found {len(sdf_files)} generated SDF files")

    # Create subdirectory for each input and copy files
    for inp in prepared_inputs:
        structure_id = inp['structure_id']
        structure_output_dir = final_output_dir / structure_id
        structure_output_dir.mkdir(parents=True, exist_ok=True)

        # Find SDF files belonging to this structure
        matching_files = [f for f in sdf_files if structure_id in str(f)]

        if matching_files:
            logger.info(f"Copying {len(matching_files)} files for structure {structure_id}")
            for sdf_file in matching_files:
                dest = structure_output_dir / sdf_file.name
                shutil.copy2(sdf_file, dest)
                logger.info(f"  Copied: {sdf_file.name} -> {dest}")
        else:
            logger.warning(f"No output files found for structure {structure_id}")


def main():
    parser = argparse.ArgumentParser(description="MolCRAFT Preprocess and Generate")
    parser.add_argument('--input_file', type=str, required=True,
                        help='Input data file path (pickle format)')
    parser.add_argument('--sampling_config', type=str, required=True,
                        help='Sampling configuration (JSON string)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='MolCRAFT checkpoint path')
    parser.add_argument('--config_path', type=str, required=True,
                        help='MolCRAFT config file path')

    args = parser.parse_args()

    # Parse sampling configuration
    sampling_config = json.loads(args.sampling_config)
    logger.info(f"Sampling config: {json.dumps(sampling_config, indent=2)}")

    # Load raw data
    raw_data_list = load_raw_data(args.input_file)

    # Prepare temporary output directory (inside container)
    workspace_dir = Path('/workspace')
    temp_output_dir = Path('/run/temp_output')

    # Dataset directory (accessible in container through mount)
    # /data is mounted to AIRDD's data root directory (DATA_ROOT)
    # crossdocked dataset is at /data/crossdocked/crossdocked_test
    dataset_dir = Path('/data/crossdocked/crossdocked_test')

    # Prepare input paths (extract protein and ligand absolute paths from entry field)
    logger.info("Extracting input paths from entry field...")
    prepared_inputs = prepare_input_paths(raw_data_list, dataset_dir)

    # MolCRAFT code directory
    molcraft_dir = workspace_dir / 'molcraft'

    # Run generation for each input
    all_outputs = []
    for inp in prepared_inputs:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {inp['name']} (structure_id: {inp['structure_id']})")
        logger.info(f"{'='*60}")

        # Create output subdirectory for this structure
        structure_temp_output = temp_output_dir / inp['structure_id']

        try:
            run_generation_for_single_input(
                protein_path=inp['protein_path'],
                ligand_path=inp['ligand_path'],
                output_dir=structure_temp_output,
                checkpoint_path=args.checkpoint,
                config_path=args.config_path,
                sampling_config=sampling_config,
                molcraft_dir=molcraft_dir,
            )
            all_outputs.append({
                'input': inp,
                'output_dir': structure_temp_output,
                'success': True,
            })
        except Exception as e:
            logger.error(f"Failed to generate for {inp['name']}: {e}")
            all_outputs.append({
                'input': inp,
                'output_dir': None,
                'success': False,
                'error': str(e),
            })

    # Organize output files to final directory
    logger.info(f"\n{'='*60}")
    logger.info("Organizing output files...")
    logger.info(f"{'='*60}")
    organize_outputs(temp_output_dir, args.output_dir, prepared_inputs)

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("Generation Summary")
    logger.info(f"{'='*60}")
    success_count = sum(1 for o in all_outputs if o['success'])
    logger.info(f"Total inputs: {len(all_outputs)}")
    logger.info(f"Successful: {success_count}")
    logger.info(f"Failed: {len(all_outputs) - success_count}")
    logger.info(f"Final output directory: {args.output_dir}")
    logger.info("All done!")


if __name__ == '__main__':
    main()
