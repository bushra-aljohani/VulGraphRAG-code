"""
Graph Schema Visualization for Paper
Creates a clean schema diagram showing node types and relationships
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ArrowStyle
import numpy as np
from pathlib import Path

# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(exist_ok=True)

def create_schema_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(14, 10), facecolor='white')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Color scheme (professional, colorblind-friendly)
    colors = {
        'Sample': '#3498DB',       # Blue
        'CWE': '#E74C3C',          # Red
        'CVE': '#F39C12',          # Orange
        'Language': '#27AE60',     # Green
        'AttackVector': '#9B59B6'  # Purple
    }
    
    # Node positions - star layout with Sample in center
    positions = {
        'Sample': (7, 5),
        'CWE': (3, 8),
        'CVE': (11, 8),
        'Language': (3, 2),
        'AttackVector': (11, 2)
    }
    
    # Node counts
    node_counts = {
        'Sample': '524,232',
        'CWE': '~800',
        'CVE': '~15,000',
        'Language': '4',
        'AttackVector': '4'
    }
    
    # Draw nodes
    box_width = 2.4
    box_height = 1.6
    
    for node_type, (x, y) in positions.items():
        color = colors[node_type]
        
        # Main box with shadow effect
        shadow = FancyBboxPatch(
            (x - box_width/2 + 0.08, y - box_height/2 - 0.08),
            box_width, box_height,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor='#2C3E50', edgecolor='none', alpha=0.3
        )
        ax.add_patch(shadow)
        
        box = FancyBboxPatch(
            (x - box_width/2, y - box_height/2),
            box_width, box_height,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor=color, edgecolor='#2C3E50', linewidth=2.5
        )
        ax.add_patch(box)
        
        # Node type label
        ax.text(x, y + 0.2, node_type, fontsize=16, fontweight='bold',
                ha='center', va='center', color='white')
        
        # Count
        ax.text(x, y - 0.35, f"({node_counts[node_type]})",
                fontsize=11, ha='center', va='center', color='white', alpha=0.95)
    
    # Define relationships with proper routing
    # Format: (from_node, to_node, label, curvature, label_offset_x, label_offset_y)
    relationships = [
        ('Sample', 'CWE', 'HAS_CWE', 0.15, -0.3, 0.4),
        ('Sample', 'CVE', 'HAS_CVE', -0.15, 0.3, 0.4),
        ('Sample', 'Language', 'WRITTEN_IN', -0.15, -0.3, -0.3),
        ('CWE', 'AttackVector', 'HAS_ATTACK_VECTOR', 0, 0.8, 0),
    ]
    
    for start, end, label, curve, lbl_ox, lbl_oy in relationships:
        x1, y1 = positions[start]
        x2, y2 = positions[end]
        
        # Calculate direction vector
        dx = x2 - x1
        dy = y2 - y1
        dist = np.sqrt(dx**2 + dy**2)
        
        # Unit vector
        ux, uy = dx/dist, dy/dist
        
        # Start and end points at box edges
        start_x = x1 + ux * box_width/2 * 1.1
        start_y = y1 + uy * box_height/2 * 1.1
        end_x = x2 - ux * box_width/2 * 1.1
        end_y = y2 - uy * box_height/2 * 1.1
        
        # Draw arrow
        arrow = FancyArrowPatch(
            (start_x, start_y), (end_x, end_y),
            connectionstyle=f"arc3,rad={curve}",
            arrowstyle=ArrowStyle('->', head_length=12, head_width=8),
            color='#34495E', linewidth=2.5,
            mutation_scale=1
        )
        ax.add_patch(arrow)
        
        # Relationship label position
        mid_x = (start_x + end_x) / 2 + curve * 2 + lbl_ox
        mid_y = (start_y + end_y) / 2 + lbl_oy
        
        # Label with background
        ax.text(mid_x, mid_y, label, fontsize=10, ha='center', va='center',
                fontweight='bold', color='#2C3E50',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                         edgecolor='#95A5A6', alpha=0.95, linewidth=1.5))
    
    # Title
    ax.text(7, 9.5, 'Vulnerability Knowledge Graph Schema', 
            fontsize=20, fontweight='bold', ha='center', va='center',
            color='#2C3E50')
    
    # Legend - horizontal at bottom
    legend_y = 0.6
    legend_items = list(colors.items())
    total_width = len(legend_items) * 2.2
    start_x = 7 - total_width/2 + 1
    
    ax.text(start_x - 1.5, legend_y, 'Node Types:', fontsize=11, fontweight='bold',
            color='#2C3E50', va='center')
    
    for i, (node_type, color) in enumerate(legend_items):
        x_pos = start_x + i * 2.2
        rect = mpatches.Rectangle((x_pos, legend_y - 0.2), 0.4, 0.4, 
                                   facecolor=color, edgecolor='#2C3E50', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x_pos + 0.55, legend_y, node_type, fontsize=10, 
                va='center', color='#2C3E50')
    
    plt.tight_layout()
    
    # Save
    output_path = DOCS_DIR / 'graph_schema.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print(f"Schema diagram saved to: {output_path}")
    
    # Also save as PDF for paper
    pdf_path = DOCS_DIR / 'graph_schema.pdf'
    plt.savefig(pdf_path, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"Schema diagram saved to: {pdf_path}")
    
    plt.show()

if __name__ == "__main__":
    create_schema_diagram()
