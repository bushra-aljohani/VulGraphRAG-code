"""
Sampled Subgraph Visualization for Paper
Exports a representative subgraph from Neo4j and creates a publication-quality figure
"""

import matplotlib.pyplot as plt
import networkx as nx
from neo4j import GraphDatabase
import numpy as np
from collections import defaultdict
import os

# Neo4j connection
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = os.getenv("NEO4J_PASSWORD")

# Color scheme matching the schema diagram
COLORS = {
    'Sample': '#4A90D9',       # Blue
    'CWE': '#E74C3C',          # Red
    'CVE': '#F39C12',          # Orange
    'Language': '#27AE60',     # Green
    'AttackVector': '#9B59B6'  # Purple
}

def get_node_type(labels):
    """Extract the primary node type from labels"""
    for label in labels:
        if label in COLORS:
            return label
    return 'Unknown'

def fetch_subgraph(limit_samples=50):
    """
    Fetch a representative subgraph from Neo4j
    Focuses on a few CWEs with their connected samples and metadata
    """
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    
    # Query to get a connected subgraph centered on popular CWEs
    query = """
    // Get top 5 most connected CWEs
    MATCH (c:CWE)<-[:HAS_CWE]-(s:Sample)
    WITH c, count(s) as sample_count
    ORDER BY sample_count DESC
    LIMIT 5
    
    // Get samples for these CWEs (limited)
    MATCH (c)<-[:HAS_CWE]-(s:Sample)
    WITH c, collect(s)[0..10] as samples
    UNWIND samples as s
    
    // Get all relationships for these samples
    OPTIONAL MATCH (s)-[:WRITTEN_IN]->(l:Language)
    OPTIONAL MATCH (s)-[:HAS_CVE]->(cve:CVE)
    OPTIONAL MATCH (c)-[:HAS_ATTACK_VECTOR]->(av:AttackVector)
    
    RETURN 
        s.id as sample_id,
        s.is_vulnerable as is_vuln,
        c.id as cwe_id,
        c.name as cwe_name,
        l.name as language,
        cve.id as cve_id,
        av.name as attack_vector
    LIMIT 200
    """
    
    nodes = {}
    edges = []
    
    with driver.session() as session:
        result = session.run(query)
        
        for record in result:
            sample_id = record['sample_id']
            cwe_id = record['cwe_id']
            language = record['language']
            cve_id = record['cve_id']
            attack_vector = record['attack_vector']
            is_vuln = record['is_vuln']
            
            # Add sample node
            sample_key = f"S_{sample_id}"
            if sample_key not in nodes:
                nodes[sample_key] = {
                    'type': 'Sample',
                    'label': f"S{str(sample_id)[-4:]}",
                    'is_vuln': is_vuln
                }
            
            # Add CWE node
            if cwe_id:
                cwe_key = f"CWE_{cwe_id}"
                if cwe_key not in nodes:
                    nodes[cwe_key] = {
                        'type': 'CWE',
                        'label': cwe_id
                    }
                edges.append((sample_key, cwe_key, 'HAS_CWE'))
            
            # Add Language node
            if language:
                lang_key = f"Lang_{language}"
                if lang_key not in nodes:
                    nodes[lang_key] = {
                        'type': 'Language',
                        'label': language
                    }
                edges.append((sample_key, lang_key, 'WRITTEN_IN'))
            
            # Add CVE node (limit to avoid clutter)
            if cve_id and len([n for n in nodes if n.startswith('CVE_')]) < 15:
                cve_key = f"CVE_{cve_id}"
                if cve_key not in nodes:
                    nodes[cve_key] = {
                        'type': 'CVE',
                        'label': cve_id[-8:] if len(cve_id) > 8 else cve_id
                    }
                edges.append((sample_key, cve_key, 'HAS_CVE'))
            
            # Add AttackVector node
            if attack_vector:
                av_key = f"AV_{attack_vector}"
                if av_key not in nodes:
                    nodes[av_key] = {
                        'type': 'AttackVector',
                        'label': attack_vector[:10]
                    }
                # Connect to CWE, not sample
                if cwe_id:
                    edges.append((cwe_key, av_key, 'HAS_ATTACK_VECTOR'))
    
    driver.close()
    return nodes, edges

def create_subgraph_visualization():
    """Create the visualization"""
    print("Fetching subgraph from Neo4j...")
    nodes, edges = fetch_subgraph()
    print(f"Retrieved {len(nodes)} nodes and {len(edges)} edges")
    
    # Create NetworkX graph
    G = nx.Graph()
    
    # Add nodes with attributes
    for node_id, attrs in nodes.items():
        G.add_node(node_id, **attrs)
    
    # Add edges (deduplicate)
    seen_edges = set()
    for src, tgt, rel in edges:
        edge_key = tuple(sorted([src, tgt]))
        if edge_key not in seen_edges:
            G.add_edge(src, tgt, relationship=rel)
            seen_edges.add(edge_key)
    
    print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(14, 10), facecolor='white')
    
    # Use spring layout with more iterations for better distribution
    # Group nodes by type for better layout
    pos = nx.spring_layout(G, k=2, iterations=100, seed=42)
    
    # Adjust positions to cluster by type
    type_centers = {
        'CWE': np.array([0, 0.8]),
        'Sample': np.array([0, 0]),
        'Language': np.array([-0.8, -0.5]),
        'CVE': np.array([0.8, 0.5]),
        'AttackVector': np.array([0.8, -0.5])
    }
    
    # Blend towards type centers
    for node in G.nodes():
        node_type = G.nodes[node].get('type', 'Sample')
        if node_type in type_centers:
            center = type_centers[node_type]
            pos[node] = pos[node] * 0.6 + center * 0.4
    
    # Draw edges first (behind nodes)
    edge_colors = []
    for u, v in G.edges():
        rel = G.edges[u, v].get('relationship', '')
        if rel == 'HAS_CWE':
            edge_colors.append('#E74C3C50')  # Red, semi-transparent
        elif rel == 'WRITTEN_IN':
            edge_colors.append('#27AE6050')  # Green
        elif rel == 'HAS_CVE':
            edge_colors.append('#F39C1250')  # Orange
        else:
            edge_colors.append('#9B59B650')  # Purple
    
    nx.draw_networkx_edges(G, pos, alpha=0.4, width=1, edge_color=edge_colors, ax=ax)
    
    # Draw nodes by type
    for node_type, color in COLORS.items():
        type_nodes = [n for n in G.nodes() if G.nodes[n].get('type') == node_type]
        if not type_nodes:
            continue
            
        # Node sizes based on type
        if node_type == 'CWE':
            node_size = 800
        elif node_type == 'Sample':
            node_size = 150
        elif node_type == 'Language':
            node_size = 600
        elif node_type == 'AttackVector':
            node_size = 500
        else:
            node_size = 400
        
        nx.draw_networkx_nodes(
            G, pos, nodelist=type_nodes,
            node_color=color, node_size=node_size,
            alpha=0.9, edgecolors='#2C3E50', linewidths=1,
            ax=ax
        )
    
    # Add labels only for non-Sample nodes (to avoid clutter)
    labels = {}
    for node in G.nodes():
        node_type = G.nodes[node].get('type', '')
        if node_type != 'Sample':
            labels[node] = G.nodes[node].get('label', '')
    
    nx.draw_networkx_labels(
        G, pos, labels, font_size=7, font_weight='bold',
        font_color='#2C3E50', ax=ax
    )
    
    # Title
    ax.set_title('Vulnerability Knowledge Graph - Sample Subgraph\n(50 Code Samples with CWE, CVE, Language, and Attack Vector Nodes)',
                 fontsize=14, fontweight='bold', color='#2C3E50', pad=20)
    
    # Legend
    legend_elements = []
    for node_type, color in COLORS.items():
        legend_elements.append(
            plt.scatter([], [], c=color, s=100, label=node_type,
                       edgecolors='#2C3E50', linewidths=1)
        )
    
    ax.legend(handles=legend_elements, loc='upper left', 
              frameon=True, fancybox=True, shadow=True,
              fontsize=10, title='Node Types', title_fontsize=11)
    
    # Statistics annotation
    type_counts = defaultdict(int)
    for node in G.nodes():
        type_counts[G.nodes[node].get('type', 'Unknown')] += 1
    
    stats_text = "Subgraph Statistics:\n"
    for t, c in sorted(type_counts.items()):
        stats_text += f"  {t}: {c}\n"
    stats_text += f"  Edges: {G.number_of_edges()}"
    
    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='bottom', horizontalalignment='right',
            family='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#ECF0F1',
                     edgecolor='#BDC3C7', alpha=0.95))
    
    ax.axis('off')
    plt.tight_layout()
    
    # Save
    output_path = 'docs/graph_subgraph.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"Subgraph visualization saved to: {output_path}")
    
    # Also save as PDF
    plt.savefig('docs/graph_subgraph.pdf', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"Subgraph visualization saved to: docs/graph_subgraph.pdf")
    
    plt.show()

if __name__ == "__main__":
    create_subgraph_visualization()
