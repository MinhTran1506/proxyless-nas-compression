import json
from graphviz import Digraph
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

# Load JSON
with open("results/architectures/discovered_architecture.json", "r") as f:
    arch = json.load(f)

dot = Digraph("DiscoveredArchitecture", format="png")
dot.attr(rankdir="LR")  # Left-to-right layout

stages = arch["stages"]

for s_idx, stage in enumerate(stages):
    with dot.subgraph(name=f"cluster_stage_{s_idx}") as c:
        c.attr(label=f"Stage {s_idx}", style="filled", color="#eaf2f8")
        
        for block in stage:
            b_idx = block["block_idx"]
            kernel = block["kernel_size"]
            exp    = block["expansion"]
            
            node_name = f"S{s_idx}_B{b_idx}"
            label = f"Block {b_idx}\nMBConv\nk={kernel}, exp={exp}"
            c.node(node_name, label, shape="box", style="rounded,filled", fillcolor="white")

# Add connections between stages
for s_idx in range(len(stages) - 1):
    for block in stages[s_idx]:
        for next_block in stages[s_idx + 1]:
            dot.edge(
                f"S{s_idx}_B{block['block_idx']}",
                f"S{s_idx+1}_B{next_block['block_idx']}"
            )

dot.render("discovered_architecture_diagram", cleanup=True)
print("Diagram saved as discovered_architecture_diagram.png")
