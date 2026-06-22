import pickle
from pathlib import Path
import numpy as np
import click

def extract_diffusion_metadata(trb_path: str):
    path = Path(trb_path).expanduser().resolve()
    
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    click.secho(f"\n[Metadata Extraction] Validating Run: {path.name}", fg="cyan", bold=True)
    
    execution_time_minutes = data.get('time', 0.0) / 60.0
    
    if 'plddt' in data:
        plddt_array = data['plddt']
        # Calculate global confidence stats across the structural frame
        mean_plddt = np.mean(plddt_array)
        max_plddt = np.max(plddt_array)
    else:
        mean_plddt, max_plddt = 0.0, 0.0
        
    click.echo(f"Local Execution Target Device: {data.get('device', 'unknown').upper()}")
    click.echo(f"Total Wall Execution Time    : {execution_time_minutes:.2f} minutes")
    
    if mean_plddt > 0:
        color = "green" if mean_plddt >= 75 else "yellow"
        click.secho(f"Mean Backbone Confidence (pLDDT): {mean_plddt:.2f}", fg=color, bold=True)
        click.echo(f"Peak Residue Confidence (Max)    : {max_plddt:.2f}")
    else:
        click.secho(f"No pLDDT score detected in this tracking branch.", fg="red")

if __name__ == "__main__":
    extract_diffusion_metadata("~/developer/bio-tools/RFdiffusion/test_outputs/ny_eso1_binder_0.trb")