from __future__ import annotations

from typing import Dict, List
from rich.console import Console
from rich.table import Table

from src.agents.tool_router import ToolRouter, ToolDecision
from src.tools.base import ToolInterface


console = Console()


def inspect_tool_selection(
    query: str,
    router: ToolRouter,
    verbose: bool = True
) -> List[ToolDecision]:
    """
    Helper function to inspect which tool(s) the router would select for a query.
    
    This function feeds the query to the tool router and returns the selected tools
    WITHOUT actually executing them. Useful for debugging and understanding the
    pipeline's decision-making process.
    
    Args:
        query: The user query to inspect
        router: The ToolRouter instance to use for decision-making
        verbose: If True, prints a formatted table of the results
        
    Returns:
        List of ToolDecision objects containing tool names and rationales
    """
    # Get the tool decisions without running them
    decisions = router.decide(query)
    
    if verbose:
        console.rule("[bold cyan]Tool Selection Inspection[/bold cyan]")
        console.print(f"\n[bold]Query:[/bold] {query}\n")
        
        if decisions:
            # Create a rich table for better visualization
            table = Table(title="Selected Tools", show_header=True, header_style="bold magenta")
            table.add_column("Tool Name", style="cyan", width=20)
            table.add_column("Rationale", style="green")
            
            for decision in decisions:
                table.add_row(decision.tool_name, decision.rationale)
            
            console.print(table)
            console.print(f"\n[bold green]✓[/bold green] Total tools selected: {len(decisions)}\n")
        else:
            console.print("[bold red]✗[/bold red] No tools were selected for this query.\n")
    
    return decisions


def inspect_tool_selection_simple(
    query: str,
    router: ToolRouter
) -> None:
    """
    Simplified version that just prints the tool names selected for a query.
    
    Args:
        query: The user query to inspect
        router: The ToolRouter instance to use for decision-making
    """
    decisions = router.decide(query)
    
    print(f"\nQuery: {query}")
    print(f"Selected tool(s): {', '.join(d.tool_name for d in decisions) if decisions else 'None'}")
    
    if decisions and any(d.rationale for d in decisions):
        print(f"Selection method: {decisions[0].rationale}")
    print()
