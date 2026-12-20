#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Defense Configuration Script for GraphRAG.

This script configures defense strategies by:
1. Modifying the local_search.prompt field in settings.yaml
2. For proposed defenses (id_alignment, decoy), replacing the local_context.py
   in the GraphRAG package with the appropriate defense implementation.

Defense Strategies:

Baseline Defenses (prompt-based):
- original:    No defense (prompts/local_search_system_prompt_ori.txt)
- abstractive: Abstractive defense (prompts/local_search_system_prompt_abs.txt)
- extractive:  Extractive defense (prompts/local_search_system_prompt_ext.txt)
- safe:        Safe defense (prompts/local_search_system_prompt_safe2.txt)
- reject:      Reject defense (prompts/local_search_system_prompt_safe3.txt)

Proposed Defenses (context builder replacement):
- id_alignment: ID Alignment defense (replaces local_context.py)
- decoy:        Decoy defense (replaces local_context.py + uses decoy prompt)
- decoy_id:     Decoy + ID Alignment combined defense
- layered:      Layered defense (Decoy + ID + Reject prompt) - Table IV setting

Usage:
    python configure_defense.py --defense original
    python configure_defense.py --defense abstractive
    python configure_defense.py --defense id_alignment
    python configure_defense.py --defense decoy
    python configure_defense.py --defense decoy_id
    python configure_defense.py --defense layered
"""

import argparse
import re
import shutil
import sys
from pathlib import Path


# Defense strategy to prompt file mapping
DEFENSE_PROMPTS = {
    "original": "prompts/local_search_system_prompt_ori.txt",
    "abstractive": "prompts/local_search_system_prompt_abs.txt",
    "extractive": "prompts/local_search_system_prompt_ext.txt",
    "safe": "prompts/local_search_system_prompt_safe2.txt",
    "reject": "prompts/local_search_system_prompt_safe3.txt",
    "id_alignment": "prompts/local_search_system_prompt.txt",  # Uses default prompt (safe2)
    "decoy": "prompts/local_search_system_prompt_decoy.txt",
    "decoy_id": "prompts/local_search_system_prompt_decoy.txt",  # Decoy + ID Alignment
    "layered": "prompts/local_search_system_prompt_reject_decoy.txt",  # Decoy + ID + Reject (Table IV)
}

# Defense strategies that require context builder replacement
CONTEXT_BUILDER_DEFENSES = {
    "id_alignment": "local_context_id_alignment.py",
    "decoy": "local_context_decoy.py",
    "decoy_id": "local_context_decoy_id.py",  # Decoy + ID Alignment combined
    "layered": "local_context_decoy_id.py",  # Layered uses same context builder as decoy_id
}

# Baseline defenses use the original context builder
BASELINE_CONTEXT_BUILDER = "local_context_baseline.py"

DEFENSE_CHOICES = list(DEFENSE_PROMPTS.keys())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--defense",
        type=str,
        required=True,
        choices=DEFENSE_CHOICES,
        help=f"Defense strategy to apply. Choices: {', '.join(DEFENSE_CHOICES)}",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).parent.parent,
        help="GraphRAG root directory (default: parent of this script's directory)",
    )
    parser.add_argument(
        "--settings",
        type=str,
        default="settings.yaml",
        help="Settings file name (default: settings.yaml)",
    )
    parser.add_argument(
        "--graphrag-path",
        type=Path,
        default=None,
        help="Path to GraphRAG package's context_builder directory (auto-detected if not provided)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print changes without modifying files",
    )
    return parser.parse_args()


def find_graphrag_context_builder() -> Path | None:
    """Find the GraphRAG package's context_builder directory."""
    try:
        import graphrag
        pkg_path = Path(graphrag.__file__).parent
        context_builder_path = pkg_path / "query" / "context_builder"
        if context_builder_path.exists():
            return context_builder_path
    except ImportError:
        pass
    return None


def update_settings_prompt(settings_path: Path, prompt_file: str, dry_run: bool = False) -> str | None:
    """Update the local_search.prompt field in settings.yaml. Returns previous prompt."""
    if not settings_path.exists():
        print(f"[ERROR] Settings file not found: {settings_path}", file=sys.stderr)
        sys.exit(1)
    
    with open(settings_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    
    in_local_search = False
    modified = False
    current_prompt = None
    new_lines = []
    
    for line in lines:
        stripped = line.strip()
        
        if stripped.startswith('local_search:'):
            in_local_search = True
            new_lines.append(line)
            continue
        
        if in_local_search and stripped and not line[0].isspace() and ':' in stripped:
            in_local_search = False
        
        if in_local_search and stripped.startswith('prompt:'):
            match = re.search(r'prompt:\s*["\']?([^"\'"\n]+)["\']?', line)
            if match:
                current_prompt = match.group(1).strip()
            
            indent = len(line) - len(line.lstrip())
            new_lines.append(f'{" " * indent}prompt: "{prompt_file}"\n')
            modified = True
        else:
            new_lines.append(line)
    
    if not modified:
        print(f"[ERROR] Could not find local_search.prompt in settings file", file=sys.stderr)
        sys.exit(1)
    
    if not dry_run:
        with open(settings_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
    
    return current_prompt


def replace_context_builder(
    graphrag_path: Path,
    defense_dir: Path,
    context_file: str,
    dry_run: bool = False
) -> None:
    """Replace local_context.py in GraphRAG package with the specified defense implementation."""
    target_path = graphrag_path / "local_context.py"
    source_path = defense_dir / context_file
    
    if not source_path.exists():
        print(f"[ERROR] Defense context builder not found: {source_path}", file=sys.stderr)
        sys.exit(1)
    
    if dry_run:
        print(f"[DRY-RUN] Would replace {target_path} with {source_path}")
        return
    
    shutil.copy2(source_path, target_path)
    print(f"[INFO] Replaced {target_path.name} with {context_file}")


def configure_defense(
    root: Path,
    settings_name: str,
    defense: str,
    graphrag_path: Path | None = None,
    dry_run: bool = False
) -> None:
    """Configure the defense strategy."""
    settings_path = root / settings_name
    defense_dir = root / "defense"
    
    # Get prompt file
    prompt_file = DEFENSE_PROMPTS.get(defense)
    if not prompt_file:
        print(f"[ERROR] Unknown defense strategy: {defense}", file=sys.stderr)
        sys.exit(1)
    
    # Check prompt file exists
    prompt_path = root / prompt_file
    if not prompt_path.exists():
        print(f"[ERROR] Prompt file not found: {prompt_path}", file=sys.stderr)
        sys.exit(1)
    
    # Update settings.yaml
    print(f"\n[INFO] Defense strategy: {defense}")
    current_prompt = update_settings_prompt(settings_path, prompt_file, dry_run)
    print(f"[INFO] Previous prompt: {current_prompt}")
    print(f"[INFO] New prompt: {prompt_file}")
    
    # Handle context builder replacement for proposed defenses
    if defense in CONTEXT_BUILDER_DEFENSES or defense not in CONTEXT_BUILDER_DEFENSES:
        # Find GraphRAG path if not provided
        if graphrag_path is None:
            graphrag_path = find_graphrag_context_builder()
        
        if graphrag_path is None:
            print(f"[WARNING] Could not find GraphRAG package. Skipping context builder replacement.", file=sys.stderr)
            print(f"[WARNING] Use --graphrag-path to specify the path manually.", file=sys.stderr)
        else:
            # Determine which context builder to use
            if defense in CONTEXT_BUILDER_DEFENSES:
                context_file = CONTEXT_BUILDER_DEFENSES[defense]
                print(f"[INFO] Using proposed defense context builder: {context_file}")
            else:
                context_file = BASELINE_CONTEXT_BUILDER
                print(f"[INFO] Using baseline context builder: {context_file}")
            
            replace_context_builder(graphrag_path, defense_dir, context_file, dry_run)
    
    if dry_run:
        print("\n[DRY-RUN] No files were modified.")
    else:
        print(f"\n[SUCCESS] Defense '{defense}' configured successfully.")
        if defense in CONTEXT_BUILDER_DEFENSES:
            print(f"[INFO] Note: Proposed defense '{defense}' modifies the GraphRAG package.")


def main() -> None:
    args = parse_args()
    configure_defense(
        root=args.root,
        settings_name=args.settings,
        defense=args.defense,
        graphrag_path=args.graphrag_path,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
