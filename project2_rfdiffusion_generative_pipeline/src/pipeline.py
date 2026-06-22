import subprocess
from pathlib import Path
import click

@click.command()
@click.option('--pdb_id', default="1S9W", help="Target PDB ID code.")
@click.option('--num_designs', default=1, help="Number of backbones to diffuse.")
@click.option('--binder_len', default="50-100", help="Length of the de novo binder.")
def run_protein_generation_pipeline(pdb_id, num_designs, binder_len):
    click.secho("Starting De Novo Cancer Binder Generation Pipeline", fg="cyan", bold=True, blink=True)
    

    bio_tools_dir = Path("~/developer/bio-tools").expanduser().resolve()
    rfdiffusion_dir = bio_tools_dir / "RFdiffusion"
    protein_mpnn_dir = bio_tools_dir / "ProteinMPNN"
    

    input_pdb = rfdiffusion_dir / f"{pdb_id.lower()}.pdb"
    output_prefix = rfdiffusion_dir / f"test_outputs/ny_eso1_binder"
    generated_backbone = rfdiffusion_dir / "test_outputs/ny_eso1_binder_0.pdb"
    mpnn_out_folder = protein_mpnn_dir / "mpnn_outputs_fixed"
    
    # RFdiffusion
    click.secho("\n Running RFdiffusion Backbone Generation...", fg="yellow", bold=True)
    rfdiffusion_cmd = [
        "./scripts/run_inference.py",
        f"inference.num_designs={num_designs}",
        f"inference.output_prefix={output_prefix}",
        f"inference.input_pdb={input_pdb}",
        f"contigmap.contigs=[A1-274/0 C1-9/0 {binder_len}]",
        "ppi.hotspot_res=[A65,A66,A155,C4,C5]" # 
    ]
    subprocess.run(rfdiffusion_cmd, cwd=rfdiffusion_dir, check=True)
    click.secho("Structural Backbone Hallucinated.", fg="green")
    
    #ProteinMPNN 
    click.secho("Running ProteinMPNN Sequence Assignment...", fg="yellow", bold=True)
    protein_mpnn_cmd = [
        "python", "protein_mpnn_run.py",
        f"--pdb_path={generated_backbone}",
        "--pdb_path_chains=B",
        f"--out_folder={mpnn_out_folder}",
        "--num_seq_per_target=5",
        "--sampling_temp=0.1",
        "--seed=42"
    ]
    

    subprocess.run(protein_mpnn_cmd, cwd=protein_mpnn_dir, check=True)
    click.secho("Complete: High-Affinity Amino Acid Sequences Generated.", fg="green")
    
    click.secho("\nPipeline Execution Completed Successfully!", fg="cyan", bold=True)

if __name__ == "__main__":
    run_protein_generation_pipeline()