"""
Knowledge Graph vs Traditional RAG Demo: Advanced Humanoids Edition

This script builds both Traditional RAG and Knowledge Graph RAG systems 
and compares their ability to answer relationship-based questions using 
a sample dataset based on Advanced Humanoid robotics.
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm

# Make sure you have these backend files created in the same folder!
from traditional_rag import TraditionalRAG
from knowledge_graph import KnowledgeGraphRAG
from comparison import compare_systems, run_comparison_suite, plot_comparison_metrics, visualize_graph

console = Console()

# Sample questions designed to highlight Knowledge Graph advantages in the Humanoid domain
DEMO_QUESTIONS = [
    "What is the relationship between the vision processing module and the motor control system in the Optimus robot?",
    "Which companies supply actuators to both Boston Dynamics and Figure AI?",
    "Explain the dependency chain from the central Agentic AI down to the hydraulic joints in the Atlas model.",
    "How does the hardware safety override system interact with the reinforcement learning algorithms?",
    "What shared AI technologies or frameworks exist between the Apptronik Apollo and the Ameca humanoid?",
    "If the spatial mapping sensor fails, which subsystem components are directly affected?",
    "List all the robots that use harmonic drive gears and map them to their parent companies."
]

def setup_environment():
    """Load and validate environment variables."""
    load_dotenv()

    required_vars = [
        "OPENAI_API_KEY",
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD"
    ]

    missing_vars = [var for var in required_vars if not os.getenv(var)]

    if missing_vars:
        console.print(f"[bold red]Error: Missing required environment variables:[/bold red]")
        for var in missing_vars:
            console.print(f"  - {var}")
        console.print("\n[yellow]Please create a .env file containing your API and Database keys.[/yellow]")
        return False

    return True

async def initialize_systems():
    """Initialize both RAG systems."""
    console.print("\n[bold cyan]Initializing Systems for Advanced Humanoids Data...[/bold cyan]\n")

    # Load configuration
    openai_api_key = os.getenv("OPENAI_API_KEY")
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_username = os.getenv("NEO4J_USERNAME")
    neo4j_password = os.getenv("NEO4J_PASSWORD")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    # Initialize Traditional RAG
    console.print("[yellow]1. Initializing Traditional RAG...[/yellow]")
    rag_system = TraditionalRAG(
        openai_api_key=openai_api_key,
        model_name=model_name,
        embedding_model=embedding_model
    )

    # Load and index documents (Make sure this file exists!)
    doc_path = Path("sample_data/advanced_humanoids.txt")
    if not doc_path.exists():
        console.print(f"[bold red]Error: Sample data not found at {doc_path}[/bold red]")
        console.print("[yellow]Please create 'sample_data/advanced_humanoids.txt' with information about robots.[/yellow]")
        return None, None

    documents = rag_system.load_documents(str(doc_path))
    rag_system.build_index(documents)
    console.print("[green][OK] Traditional RAG initialized[/green]\n")

    # Initialize Knowledge Graph RAG
    console.print("[yellow]2. Initializing Knowledge Graph RAG...[/yellow]")
    kg_system = KnowledgeGraphRAG(
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_username,
        neo4j_password=neo4j_password,
        openai_api_key=openai_api_key,
        model_name=model_name
    )

    await kg_system.graphiti.build_indices_and_constraints()

    stats = kg_system.get_graph_statistics()
    if stats['total_nodes'] > 0:
        console.print(f"[yellow]Found existing graph with {stats['total_nodes']} nodes[/yellow]")
        rebuild = Confirm.ask("Do you want to rebuild the humanoid knowledge graph?", default=False)
        if rebuild:
            kg_system.clear_graph()
            stats = kg_system.get_graph_statistics()

    if stats['total_nodes'] == 0:
        console.print("[yellow]Building knowledge graph for Humanoids (this may take a few minutes)...[/yellow]")
        doc_texts = [doc.page_content for doc in documents]
        await kg_system.add_documents_to_graph(doc_texts, source="advanced_humanoids_docs")

        stats = kg_system.get_graph_statistics()
        console.print(f"[green][OK] Knowledge Graph initialized[/green]")
        console.print(f"  - Nodes: {stats['total_nodes']}")
        console.print(f"  - Relationships: {stats['total_relationships']}")
    else:
        console.print(f"[green][OK] Using existing Knowledge Graph[/green]")
        console.print(f"  - Nodes: {stats['total_nodes']}")
        console.print(f"  - Relationships: {stats['total_relationships']}\n")

    return rag_system, kg_system

async def run_single_comparison(rag_system, kg_system):
    console.print("\n[bold cyan]Single Question Comparison[/bold cyan]\n")
    console.print("[yellow]Suggested questions:[/yellow]")
    for i, q in enumerate(DEMO_QUESTIONS, 1):
        console.print(f"  {i}. {q}")

    console.print("\n[yellow]Enter a question number (1-7) or type your own question:[/yellow]")
    user_input = Prompt.ask("Question")

    if user_input.isdigit() and 1 <= int(user_input) <= len(DEMO_QUESTIONS):
        question = DEMO_QUESTIONS[int(user_input) - 1]
    else:
        question = user_input

    await compare_systems(rag_system, kg_system, question, verbose=True)

async def run_full_comparison_suite(rag_system, kg_system):
    console.print("\n[bold cyan]Running Full Comparison Suite[/bold cyan]\n")
    confirm = Confirm.ask("Continue?", default=True)
    if not confirm:
        return

    results = await run_comparison_suite(rag_system, kg_system, DEMO_QUESTIONS)
    plot_comparison_metrics(results, "humanoid_comparison_metrics.png")
    console.print("[green][OK] Metrics plot saved to: humanoid_comparison_metrics.png[/green]")

def visualize_knowledge_graph(kg_system):
    console.print("\n[bold cyan]Generating Knowledge Graph Visualization[/bold cyan]\n")
    visualize_graph(
        neo4j_uri=os.getenv("NEO4J_URI"),
        neo4j_user=os.getenv("NEO4J_USERNAME"),
        neo4j_password=os.getenv("NEO4J_PASSWORD"),
        output_file="humanoid_knowledge_graph.html",
        max_nodes=100
    )
    console.print("[green][OK] Visualization saved to: humanoid_knowledge_graph.html[/green]")

async def interactive_mode(rag_system, kg_system):
    console.print("\n[bold cyan]Interactive Mode[/bold cyan]\n")
    console.print("[yellow]Ask questions about Advanced Humanoids (type 'exit' to quit)[/yellow]\n")
    while True:
        question = Prompt.ask("\n[bold]Your question[/bold]")
        if question.lower() in ['exit', 'quit', 'q']:
            break
        await compare_systems(rag_system, kg_system, question, verbose=True)

async def main():
    console.print(Panel.fit(
        "[bold green]Knowledge Graph vs Traditional RAG Demo[/bold green]\n"
        "[bold white]Domain: Advanced Humanoids[/bold white]\n"
        "Demonstrating why graph databases excel at tracking hardware/software relationships.",
        border_style="green"
    ))

    if not setup_environment():
        return

    rag_system, kg_system = await initialize_systems()
    if not rag_system or not kg_system:
        return

    while True:
        console.print("\n" + "=" * 80)
        console.print("[bold cyan]Demo Menu: Advanced Humanoids[/bold cyan]")
        console.print("=" * 80)
        console.print("1. Run single question comparison")
        console.print("2. Run full comparison suite (all demo questions)")
        console.print("3. Visualize humanoid knowledge graph")
        console.print("4. Interactive mode (ask your own questions)")
        console.print("5. Exit")

        choice = Prompt.ask("\n[bold]Select an option[/bold]", choices=["1", "2", "3", "4", "5"])

        if choice == "1":
            await run_single_comparison(rag_system, kg_system)
        elif choice == "2":
            await run_full_comparison_suite(rag_system, kg_system)
        elif choice == "3":
            visualize_knowledge_graph(kg_system)
        elif choice == "4":
            await interactive_mode(rag_system, kg_system)
        elif choice == "5":
            console.print("\n[bold green]Thank you for using the demo![/bold green]")
            kg_system.close()
            break

if __name__ == "__main__":
    asyncio.run(main())