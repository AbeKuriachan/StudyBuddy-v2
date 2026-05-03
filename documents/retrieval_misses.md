# Retrieval Misses Diagnosis

## Miss 1: Question 2 - "What is the function of the nucleus?"
**Top-1 Chunk ID**: `c3195c6d-e373-4472-862c-1ab8abb00238`
**Wrong Chunk Text**: 
> "#### 2.3.1 Why do eukaryotic cells need these organelles? Eukaryotic cells carry out various life processes... The nucleus has a double-layered covering... contains chromosomes... inheritance of characters... The Endoplasmic Reticulum (ER) is a large organelle... Golgi apparatus was first observed..."
**Diagnosis**: This is a **chunking miss**; the chunk is too large (957 tokens) and groups the nucleus together with the ER and Golgi apparatus, which dilutes the specific functional description of the nucleus.

## Miss 2: Question 8 - "Where do cellular activities basically take place?"
**Top-1 Chunk ID**: `c3195c6d-e373-4472-862c-1ab8abb00238`
**Wrong Chunk Text**: 
> "#### 2.3.1 Why do eukaryotic cells need these organelles? Eukaryotic cells carry out various life processes in different cell organelles independently at the same time. Cell organelles help in building new materials, removing waste, and providing energy to the cell. They work together to perform all functions of a cell. In other words, a cell is like a tiny living factory, with each of its part doing a specific job..."
**Diagnosis**: This is **bad retrieval ranking**; the embedding strongly associated "cellular activities" with the broad semantic concept of "life processes in different cell organelles", missing the specific concise definition of cytoplasm as the main arena of activities.

## Miss 3: Question 9 - "How do substances like carbon dioxide move in and out of a cell?"
**Top-1 Chunk ID**: `09b84d47-9523-4e43-b38c-e46a85249c87`
**Wrong Chunk Text**:
> "##### What if ... a cell is kept in salt or sugar solutions of different concentrations? Solute concentration of extracellular medium = Solute concentration of intracellular medium — Isotonic solution... The membrane has a lipid bilayer... Proteins in the membrane act like gatekeepers in helping substances pass through."
**Diagnosis**: This is an **embedding limitation**; the vector representation over-indexed on the generic movement of "substances" (isotonic/hypertonic concepts and protein gatekeepers) rather than the specific keyword "carbon dioxide", which is explained in a different chunk describing diffusion.
