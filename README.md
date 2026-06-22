# Structural Protein AI Portfolio

This repository is a collection of engineering projects designed to master modern deep learning tools and generative pipelines used in structural protein biotechnology. The projects bridge the gap between sequence-based representation learning and de novo geometric design.

---

## Project 1: Sequence-to-Property Prediction using ESM-2

### Objective
Test whether neural network protein language models can accurately predict global biophysical properties, specifically thermostability (melting temperature, Tm), directly from an amino acid sequence alone without relying on structural coordinates or multiple sequence alignments (MSAs).

### Technical Stack
* **Frameworks:** PyTorch, Hugging Face Transformers
* **Model:** ESM-2 (`esm2_t6_8M_UR50D`)

### Engineering Execution
1. **Data Engineering & Leakage Prevention:** Utilized the curated FLIP Meltome Atlas dataset. Implemented a strict homology-partitioned split partitioned via MMseqs2 at a 20% sequence identity threshold. This ensures the model is evaluated on genuinely novel protein families rather than memorizing homologous training examples.
2. **Architecture:** Loaded the pre-trained 8-million parameter ESM-2 backbone and froze its weights to preserve representation learning. Attached a custom linear regression head to the mean-pooled output embedding vector.
3. **Training:** Fine-tuned the regression layer using Mean Squared Error (MSE) loss.

---

## Project 2: The Complete Generative Pipeline (De Novo Design)

### Objective
Implement the current industry-standard workflow for de novo protein design by linking three distinct deep learning models to generate a novel, stable, amino-acid monomer protein from scratch and validate it mathematically.

### Technical Stack
* **Generation & Sequence Design:** RFdiffusion, ProteinMPNN
* **In Silico Validation:** ColabFold (AlphaFold 2)
* **Analysis:** PyMOL

### Engineering Execution
1. **Target-Conditioned Generation (RFdiffusion):** Executed RFdiffusion in a motif-conditioned mode using mapped hotspot coordinates on the NY-ESO-1 target complex (PDB: 1S9W). The model hallucinated a novel binder backbone explicitly engineered to present compatible functional groups to the target interface.
2. **Inverse Folding & Sequence Design (ProteinMPNN):** Fed the generated binder backbone coordinates into ProteinMPNN. This graph neural network solved the inverse folding problem, outputting 5 optimal amino acid sequence variants engineered to stabilize the hallucinated backbone conformation.
3. **In Silico Validation (ColabFold):** Conducted a forward-folding verification by passing the lead sequence candidate into AlphaFold2 via ColabFold. Evaluated structural viability by calculating the Root Mean Square Deviation (RMSD) via the `cealign` algorithm between the AlphaFold2 prediction and the original RFdiffusion scaffold.

---
(Note: Due to conflicting CUDA constraints and legacy package dependencies for RFdiffusion and ProteinMPNN, Project 2 components are orchestrated via isolated environments).
