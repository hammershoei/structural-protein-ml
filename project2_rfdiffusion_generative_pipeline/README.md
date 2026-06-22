# De Novo Design of Proteins

## Project Overview
The focus of this project was to learn and implement the end-to-end *de novo* protein design pipeline: translating a specific structural problem, creating a binder for a target protein, into an optimized sequence using generative deep learning models.

In this project, I tried to hallucinate a novel binder protein to target the **NY-ESO-1 cancer antigen** (Chain C on the protein structure **PDB: 1S9W**).

---

## Tools Used
* **PyMOL** (Hotspot identification & structural alignment)
* **RFdiffusion** (Generative backbone scaffolding)
* **ProteinMPNN** (Sequence generation)
* **AlphaFold2 via ColabFold v1.6.1** (*In silico* folding validation)

---

## The Pipeline

### 1. Hotspot Identification
Before running the generative models, I first identified the critical interaction hotspots by using **PyMOL**:
1. I found the hotspots on the NY-ESO-1 peptide by locating the two residues with the most exposed surface area: **C4** and **C5**.
2. I then selected the atoms that had contact within 4.5 Å of those residues, which led me to pick three specific anchoring residues on Chain A: **A65**, **A66**, and **A155**.

### 2. Backbone Generation (RFdiffusion)
Using the mapped hotspot coordinates to guide the generation, I ran **RFdiffusion** to generate a custom backbone scaffold.

**Inference Command:**
```
./scripts/run_inference.py \
  inference.num_designs=1 \
  inference.output_prefix=test_outputs/ny_eso1_binder \
  inference.input_pdb=1S9W.pdb \
  'contigmap.contigs=[A1-274/0 C1-9/0 50-80]' \
  'ppi.hotspot_res=[A65,A66,A155,C4,C5]'
```

**Outputs & Validation:**
* **Log File:** Detailed generation data can be reviewed in the [RFdiffusion Log](outputs/rfdiffusion.log).
* **[Structural Backbone](outputs/ny_eso1_binder_0.pdb):** The raw 3D coordinate model generated via RFdiffusion. It featured an average backbone confidence (pLDDT) of **90%** and a localized motif RMSD of **0.11 Å**.
* **Visual Structure:** A PNG visualization of the generated binder complexed with the target protein can be seen here: `project2_rfdiffusion_generative_pipeline/outputs/ny_eso1_binder.png` (or view local image: [binder.png](outputs/ny_eso1_binder.png)).

### 3. Fixed-Backbone Design (ProteinMPNN)
Because the initial RFdiffusion backbone does not have amino acid residues specified, I ran **ProteinMPNN** to predict what specific sequence of residues might successfully fold into that exact backbone shape.

* **[Engineered Sequences](./outputs/mpnn_sequences.fa):** The model resolved 5 final sequence variants.

**Candidate Selection:**
Out of the 5 generated ProteinMPNN variants, **Sample 5** was selected as the lead candidate for *in silico* folding validation. 
* It demonstrated the lowest negative log-likelihood score (**1.0659**), indicating optimal backbone compatibility. 
* Crucially, Sample 5 was chosen over Sample 4 to filter out an unpaired cysteine residue (**C44**). This step mitigates the risk of covalent aggregation during downstream wet-lab expression while preserving a robust hydrophobic core layout.

### 4. Forward Folding Validation (AlphaFold2)
Lastly, I ran a forward-folding check of the Sample 5 sequence using **AlphaFold2** via [ColabFold](https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/AlphaFold2.ipynb). 

* **Results Folder:** The raw prediction outputs are located in `project2_rfdiffusion_generative_pipeline/outputs/colabfold_predictions`.
* **Visual Overlay:** A PNG showing the alignment between the generated design backbone and the AlphaFold2 predicted structure can be seen here: [overlap](project2_rfdiffusion_generative_pipeline/outputs/cealign.png).

---

## Conclusion & Findings
To evaluate the success of the design, I performed a structural alignment check in PyMOL using the `cealign` command between my design model and the predicted AlphaFold2 structure. 

The alignment yielded an **RMSD of 9.231702 Å over 72 residues**. Because of this high structural deviation, the results showed that the two proteins are fundamentally different in shape, meaning I have not created a functional binder this time. This emphasizes the iterative nature of *de novo* design and the necessity of generating/filtering larger design batches.