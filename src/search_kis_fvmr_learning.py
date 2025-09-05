"""Enhanced FVMR Search with Learning Capabilities.

Có thể học từ:
1. User click feedback
2. Query reformulation 
3. Relevance feedback
4. Query-result patterns
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, Counter

import numpy as np
import pandas as pd

try:
    from .search_kis_fvmr_indexed import FVMRSearcher
    from .embedding import encode_text
    from .config import INDEX_DIR
except ImportError:
    # Fallback for direct script execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent))
    
    # Fix the nested import issue
    import search_kis_fvmr_indexed
    import embedding
    import config
    
    FVMRSearcher = search_kis_fvmr_indexed.FVMRSearcher
    encode_text = embedding.encode_text
    INDEX_DIR = config.INDEX_DIR

LEARNING_DATA_FILE = INDEX_DIR / "search_learning.json"


class LearningFVMRSearcher(FVMRSearcher):
    """FVMR Searcher với khả năng học từ user feedback."""
    
    def __init__(self):
        super().__init__()
        self.learning_data = self._load_learning_data()
        self.session_data = []  # Track current session
        
    def _load_learning_data(self) -> Dict:
        """Load historical learning data."""
        if LEARNING_DATA_FILE.exists():
            with open(LEARNING_DATA_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {
            'query_clicks': defaultdict(list),  # query -> [clicked_results]
            'query_expansions': {},  # query -> better_query
            'popular_results': defaultdict(int),  # video_frame -> click_count
            'query_patterns': defaultdict(list),  # pattern -> successful_queries
        }
    
    def _save_learning_data(self):
        """Save learning data to disk."""
        INDEX_DIR.mkdir(exist_ok=True)
        with open(LEARNING_DATA_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.learning_data, f, indent=2, ensure_ascii=False)
    
    def search_with_learning(self, query: str, top_k: int = 10, 
                           use_learning: bool = True) -> List[Dict]:
        """Search với learning enhancements."""
        
        # 1. Query expansion từ learning
        if use_learning:
            expanded_query = self._expand_query_from_learning(query)
            if expanded_query != query:
                print(f"[Learning] Expanded: '{query}' → '{expanded_query}'")
                query = expanded_query
        
        # 2. Basic search
        results = self.search(query, top_k * 2)  # Get more for reranking
        
        # 3. Rerank với learning data
        if use_learning:
            results = self._rerank_with_learning(query, results)
        
        # 4. Track session
        self.session_data.append({
            'timestamp': time.time(),
            'query': query,
            'results': [r['video_id'] + '_' + str(r['frame_idx']) for r in results[:top_k]]
        })
        
        return results[:top_k]
    
    def _expand_query_from_learning(self, query: str) -> str:
        """Expand query dựa trên learning data."""
        query_lower = query.lower()
        
        # Kiểm tra exact matches
        if query_lower in self.learning_data['query_expansions']:
            return self.learning_data['query_expansions'][query_lower]
        
        # Kiểm tra partial matches
        for learned_query, expansion in self.learning_data['query_expansions'].items():
            if query_lower in learned_query or learned_query in query_lower:
                # Blend original + learned
                return f"{query} {expansion}".strip()
        
        return query
    
    def _rerank_with_learning(self, query: str, results: List[Dict]) -> List[Dict]:
        """Rerank results dựa trên learning data."""
        
        for result in results:
            frame_key = f"{result['video_id']}_{result['frame_idx']}"
            
            # Boost popular results
            popularity_boost = self.learning_data['popular_results'].get(frame_key, 0) * 0.01
            
            # Boost results that were clicked for similar queries
            click_boost = 0
            for clicked_frame in self.learning_data['query_clicks'].get(query.lower(), []):
                if clicked_frame == frame_key:
                    click_boost = 0.1
                    break
            
            # Apply boosts
            result['score'] += popularity_boost + click_boost
            result['learning_boost'] = popularity_boost + click_boost
        
        # Re-sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        return results
    
    def record_click(self, query: str, video_id: str, frame_idx: int):
        """Record user click for learning."""
        query_lower = query.lower()
        frame_key = f"{video_id}_{frame_idx}"
        
        # Track click
        self.learning_data['query_clicks'][query_lower].append(frame_key)
        self.learning_data['popular_results'][frame_key] += 1
        
        print(f"[Learning] Recorded click: {query} → {frame_key}")
        self._save_learning_data()
    
    def record_query_expansion(self, original_query: str, better_query: str):
        """Record better query formulation."""
        self.learning_data['query_expansions'][original_query.lower()] = better_query
        print(f"[Learning] Learned expansion: '{original_query}' → '{better_query}'")
        self._save_learning_data()
    
    def provide_feedback(self, query: str, good_results: List[Tuple[str, int]], 
                        bad_results: List[Tuple[str, int]] = None):
        """Provide relevance feedback."""
        query_lower = query.lower()
        
        # Record good results
        for video_id, frame_idx in good_results:
            self.record_click(query, video_id, frame_idx)
        
        # Could implement negative feedback too
        if bad_results:
            # For now, just reduce their popularity slightly
            for video_id, frame_idx in bad_results:
                frame_key = f"{video_id}_{frame_idx}"
                self.learning_data['popular_results'][frame_key] = max(
                    0, self.learning_data['popular_results'][frame_key] - 1
                )
        
        self._save_learning_data()
    
    def get_learning_stats(self) -> Dict:
        """Get learning statistics."""
        return {
            'total_queries_learned': len(self.learning_data['query_expansions']),
            'total_clicks_recorded': sum(len(clicks) for clicks in self.learning_data['query_clicks'].values()),
            'most_popular_results': sorted(
                self.learning_data['popular_results'].items(), 
                key=lambda x: x[1], reverse=True
            )[:10],
            'top_learned_expansions': dict(list(self.learning_data['query_expansions'].items())[:10])
        }
    
    def interactive_search_with_learning(self):
        """Interactive search với learning feedback."""
        print("\n=== 🧠 Interactive Search with Learning ===")
        print("Commands:")
        print("  'search: <query>' - Search with learning")
        print("  'click: <rank>' - Record click on result")
        print("  'expand: <original> -> <better>' - Teach better query")
        print("  'stats' - Show learning statistics")
        print("  'quit' - Exit")
        
        last_results = []
        last_query = ""
        
        while True:
            try:
                command = input("\n🔍 Command: ").strip()
                
                if command.lower() in ['quit', 'exit', '']:
                    break
                
                if command.startswith('search:'):
                    query = command[7:].strip()
                    if not query:
                        print("Please provide a query")
                        continue
                    
                    print(f"\n🔍 Searching: '{query}'")
                    start_time = time.time()
                    
                    results = self.search_with_learning(query, top_k=10)
                    search_time = (time.time() - start_time) * 1000
                    
                    print(f"\n📊 Found {len(results)} results in {search_time:.1f}ms:")
                    for r in results:
                        boost_info = f" (+{r.get('learning_boost', 0):.3f})" if r.get('learning_boost', 0) > 0 else ""
                        print(f"  {r['rank']}. 🎬 {r['video_id']} frame {r['frame_idx']} "
                              f"(score: {r['score']:.4f}{boost_info})")
                    
                    last_results = results
                    last_query = query
                
                elif command.startswith('click:'):
                    try:
                        rank = int(command[6:].strip())
                        if not last_results or rank < 1 or rank > len(last_results):
                            print("Invalid rank or no recent results")
                            continue
                        
                        result = last_results[rank - 1]
                        self.record_click(last_query, result['video_id'], result['frame_idx'])
                        print(f"✅ Recorded click on rank {rank}")
                        
                    except ValueError:
                        print("Invalid rank number")
                
                elif command.startswith('expand:'):
                    try:
                        expansion = command[7:].strip()
                        if '->' not in expansion:
                            print("Format: expand: <original> -> <better>")
                            continue
                        
                        original, better = expansion.split('->', 1)
                        self.record_query_expansion(original.strip(), better.strip())
                        print("✅ Query expansion learned")
                        
                    except Exception as e:
                        print(f"Error: {e}")
                
                elif command.lower() == 'stats':
                    stats = self.get_learning_stats()
                    print("\n📈 Learning Statistics:")
                    print(f"  Learned query expansions: {stats['total_queries_learned']}")
                    print(f"  Total clicks recorded: {stats['total_clicks_recorded']}")
                    
                    if stats['most_popular_results']:
                        print("  Most popular results:")
                        for frame_key, count in stats['most_popular_results']:
                            print(f"    {frame_key}: {count} clicks")
                    
                    if stats['top_learned_expansions']:
                        print("  Learned expansions:")
                        for orig, expanded in stats['top_learned_expansions'].items():
                            print(f"    '{orig}' → '{expanded}'")
                
                else:
                    print("Unknown command. Type 'quit' to exit.")
                    
            except KeyboardInterrupt:
                break
        
        print("\n👋 Learning session saved!")


# CLI interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="FVMR Search with Learning")
    parser.add_argument("--query", help="Search query")
    parser.add_argument("--top", type=int, default=5, help="Number of results")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode with learning")
    parser.add_argument("--stats", action="store_true", help="Show learning stats")
    parser.add_argument("--no-learning", action="store_true", help="Disable learning features")
    
    args = parser.parse_args()
    
    searcher = LearningFVMRSearcher()
    
    if args.stats:
        stats = searcher.get_learning_stats()
        print("Learning Statistics:")
        print(f"  Learned expansions: {stats['total_queries_learned']}")
        print(f"  Total clicks: {stats['total_clicks_recorded']}")
        for frame_key, count in stats['most_popular_results']:
            print(f"  Popular: {frame_key} ({count} clicks)")
        exit(0)
    
    if args.interactive:
        searcher.interactive_search_with_learning()
    elif args.query:
        results = searcher.search_with_learning(
            args.query, 
            top_k=args.top, 
            use_learning=not args.no_learning
        )
        df = pd.DataFrame(results)
        df.to_csv(sys.stdout, index=False)
    else:
        parser.print_help()
