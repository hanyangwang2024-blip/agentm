# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Dict, Any, Tuple, Optional
from .base import BaseMemory
import numpy as np
from collections import deque

try:
    from FlagEmbedding import FlagModel
    FLAGEMBEDDING_AVAILABLE = True
except ImportError:
    FLAGEMBEDDING_AVAILABLE = False
    FlagModel = None

class SimpleMemory(BaseMemory):
    """
    Memory manager: responsible for storing & fetching per‑environment history records.
    Now with fixed-length maintenance to avoid unbounded growth.
    """
    def __init__(self, max_length: Optional[int] = None):
        """
        Args:
            max_length (Optional[int]): Maximum number of records to keep per environment.
                If None, stores all records (old behavior). If set, maintains a fixed-length
                deque that automatically discards oldest records when full.
        """
        self._data = None
        self.keys = None
        self.batch_size = 0
        self.max_length = max_length

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return list(self._data[idx])

    def reset(self, batch_size: int):
        if self._data is not None:
            self._data.clear()
        # Use deque with maxlen for automatic fixed-length maintenance
        if self.max_length is not None:
            self._data = [deque(maxlen=self.max_length) for _ in range(batch_size)]
        else:
            self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.
        With max_length set, automatically maintains fixed size by discarding oldest records.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'text_obs', 'action'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
        """
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length (int):
                Maximum number of past steps to retrieve per environment.
            obs_key (str, default="text_obs"):
                The key name used to access the observation in stored records.
                For example: "text_obs" or "Observation", depending on the environment.
            action_key (str, default="action"):
                The key name used to access the action in stored records.
                For example: "action" or "Action".
        Returns:
            memory_contexts : List[str]
                A list of formatted action history strings for each environment.
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment.
        """
        memory_contexts, valid_lengths = [], []

        for env_idx in range(self.batch_size):
            recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len

            lines = []
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                act = rec[action_key]
                obs = rec[obs_key]
                lines.append(
                    f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
                )

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return memory_contexts, valid_lengths
    

class SearchMemory(BaseMemory):
    """
    Memory manager for search tasks: responsible for storing & fetching
    Now with fixed-length maintenance.
    """
    def __init__(self, max_length: Optional[int] = None):
        """
        Args:
            max_length (Optional[int]): Maximum number of records to keep per environment.
                If None, stores all records. If set, maintains a fixed-length deque.
        """
        self._data = None
        self.keys = None
        self.batch_size = 0
        self.max_length = max_length

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return list(self._data[idx])

    def reset(self, batch_size: int):
        if self._data is not None:
            self._data.clear()
        # Use deque with maxlen for automatic fixed-length maintenance
        if self.max_length is not None:
            self._data = [deque(maxlen=self.max_length) for _ in range(batch_size)]
        else:
            self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.
        With max_length set, automatically maintains fixed size by discarding oldest records.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'text_obs', 'action'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
        """
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})

    def fetch(
        self,
        history_length: int,
        obs_key: str,
        action_key: str,
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length (int):
                Maximum number of past steps to retrieve per environment.
            obs_key (str):
                The key name used to access the observation in stored records.
                For example: "text_obs" or "Observation", depending on the environment.
            action_key (str):
                The key name used to access the action in stored records.
                For example: "action" or "Action".
        Returns:
            memory_contexts : List[str]
                A list of formatted action history strings for each environment.
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment.
        """
        memory_contexts, valid_lengths = [], []

        for env_idx in range(self.batch_size):
            recent = list(self._data[env_idx])[-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len

            lines = []
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                act = rec[action_key]
                obs = rec[obs_key]
                lines.append(
                    f"Step {step_num}:{act} {obs}\n"
                )

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return memory_contexts, valid_lengths


class RAGMemory(BaseMemory):
    """
    RAG-enhanced memory manager: combines fixed-length recent memory with 
    retrieval-augmented generation for long-term memory.
    
    This class maintains:
    1. Short-term memory: Recent N interactions (fixed length)
    2. Long-term memory: All historical interactions with retrieval capability
    3. Embedding-based retrieval using BAAI FlagEmbedding
    """
    def __init__(
        self, 
        max_recent_length: int = 10,
        use_simple_similarity: bool = True,
        embedding_model_name: str = 'BAAI/bge-large-zh-v1.5',
        query_instruction: str = "为这个句子生成表示以用于检索相关文章：",
        use_fp16: bool = True,
        device: Optional[str] = None
    ):
        """
        Args:
            max_recent_length (int): Maximum number of recent records to keep in short-term memory.
            use_simple_similarity (bool): If True, use simple text similarity; 
                                          if False, use FlagEmbedding for retrieval.
            embedding_model_name (str): Name of the FlagEmbedding model to use.
            query_instruction (str): Instruction prefix for query encoding.
            use_fp16 (bool): Whether to use FP16 for faster computation.
            device (Optional[str]): Device to run the model on ('cuda', 'cpu', etc.). 
                                   If None, automatically selects.
        """
        self._recent_data = None  # Short-term memory (deque with fixed length)
        self._longterm_data = None  # Long-term memory (all records)
        self._longterm_embeddings = None  # Embeddings for long-term memory
        self.keys = None
        self.batch_size = 0
        self.max_recent_length = max_recent_length
        self.use_simple_similarity = use_simple_similarity
        
        # Embedding model configuration
        self.embedding_model_name = embedding_model_name
        self.query_instruction = query_instruction
        self.use_fp16 = use_fp16
        self.device = device
        self._embedding_model = None  # Lazy loading
    
    @property
    def embedding_model(self):
        """Lazy loading of embedding model."""
        if self._embedding_model is None and not self.use_simple_similarity:
            if not FLAGEMBEDDING_AVAILABLE:
                raise ImportError(
                    "FlagEmbedding is not installed. Please install it with: "
                    "pip install FlagEmbedding"
                )
            
            model_kwargs = {
                'query_instruction_for_retrieval': self.query_instruction,
                'use_fp16': self.use_fp16
            }
            if self.device is not None:
                model_kwargs['devices'] = self.device
            
            self._embedding_model = FlagModel(self.embedding_model_name, **model_kwargs)
        
        return self._embedding_model
        
    def __len__(self):
        return len(self._recent_data)

    def __getitem__(self, idx):
        return list(self._recent_data[idx])

    def reset(self, batch_size: int):
        if self._recent_data is not None:
            self._recent_data.clear()
            self._longterm_data.clear()
            if self._longterm_embeddings is not None:
                self._longterm_embeddings.clear()
        
        # Short-term: fixed-length deque
        self._recent_data = [deque(maxlen=self.max_recent_length) for _ in range(batch_size)]
        # Long-term: unlimited list for retrieval
        self._longterm_data = [[] for _ in range(batch_size)]
        # Long-term embeddings: store embeddings for each memory
        self._longterm_embeddings = [[] for _ in range(batch_size)]
        
        self.batch_size = batch_size
        self.keys = None

    def store(
        self, 
        record: Dict[str, List[Any]], 
        obs_key: str = "text_obs", 
        action_key: str = "action"
    ):
        """
        Store a new record in both short-term and long-term memory.
        If using embeddings, compute and store embeddings for retrieval.
        
        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'text_obs', 'action'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
            obs_key (str): Key for observation in records (needed for embedding).
            action_key (str): Key for action in records (needed for embedding).
        """
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        # Prepare texts for batch embedding if using embedding-based retrieval
        if not self.use_simple_similarity:
            texts_to_embed = []
            for env_idx in range(self.batch_size):
                obs_text = str(record[obs_key][env_idx])
                action_text = str(record[action_key][env_idx])
                combined_text = f"{obs_text} {action_text}"
                texts_to_embed.append(combined_text)
            
            # Batch encode all texts at once for efficiency
            embeddings = self.embedding_model.encode(texts_to_embed)

        for env_idx in range(self.batch_size):
            record_item = {k: record[k][env_idx] for k in self.keys}
            # Add to short-term memory (auto-discards oldest if full)
            self._recent_data[env_idx].append(record_item)
            # Add to long-term memory (unlimited)
            self._longterm_data[env_idx].append(record_item)
            
            # Store embedding if using embedding-based retrieval
            if not self.use_simple_similarity:
                self._longterm_embeddings[env_idx].append(embeddings[env_idx])

    def _compute_similarity_simple(self, query: str, candidate: str) -> float:
        """
        Compute simple token-based Jaccard similarity between query and candidate.
        
        Args:
            query (str): Query text
            candidate (str): Candidate text
            
        Returns:
            float: Similarity score
        """
        # Simple token-based Jaccard similarity
        query_tokens = set(query.lower().split())
        candidate_tokens = set(candidate.lower().split())
        if len(query_tokens) == 0 or len(candidate_tokens) == 0:
            return 0.0
        intersection = len(query_tokens & candidate_tokens)
        union = len(query_tokens | candidate_tokens)
        return intersection / union if union > 0 else 0.0

    def retrieve(
        self,
        query_texts: List[str],
        top_k: int = 5,
        obs_key: str = "text_obs",
        action_key: str = "action"
    ) -> List[List[Dict[str, Any]]]:
        """
        Retrieve top-k most relevant memories from long-term memory.
        Uses either simple text similarity or embedding-based retrieval.
        
        Args:
            query_texts (List[str]): Query texts for each environment (batch_size)
            top_k (int): Number of top relevant memories to retrieve
            obs_key (str): Key for observation in records
            action_key (str): Key for action in records
            
        Returns:
            List[List[Dict]]: For each environment, a list of top-k relevant memory records
        """
        retrieved_memories = []
        
        if self.use_simple_similarity:
            # Simple text-based retrieval
            for env_idx in range(self.batch_size):
                query = query_texts[env_idx]
                longterm_records = self._longterm_data[env_idx]
                
                if len(longterm_records) == 0:
                    retrieved_memories.append([])
                    continue
                
                # Compute similarity scores for all long-term memories
                scores = []
                for record in longterm_records:
                    # Combine obs and action for similarity computation
                    obs_text = str(record.get(obs_key, ""))
                    action_text = str(record.get(action_key, ""))
                    candidate_text = f"{obs_text} {action_text}"
                    score = self._compute_similarity_simple(query, candidate_text)
                    scores.append(score)
                
                # Get top-k indices
                scores_array = np.array(scores)
                top_k_indices = np.argsort(scores_array)[-top_k:][::-1]
                
                # Retrieve top-k records
                top_k_records = [longterm_records[idx] for idx in top_k_indices]
                retrieved_memories.append(top_k_records)
        else:
            # Embedding-based retrieval
            # Batch encode all queries at once for efficiency
            query_embeddings = self.embedding_model.encode_queries(query_texts)
            
            for env_idx in range(self.batch_size):
                longterm_records = self._longterm_data[env_idx]
                longterm_embeddings = self._longterm_embeddings[env_idx]
                
                if len(longterm_records) == 0:
                    retrieved_memories.append([])
                    continue
                
                # Compute cosine similarity: query_embedding @ passage_embeddings.T
                query_emb = query_embeddings[env_idx:env_idx+1]  # Shape: (1, dim)
                passage_embs = np.array(longterm_embeddings)  # Shape: (num_memories, dim)
                
                # Compute similarity scores
                scores = (query_emb @ passage_embs.T).flatten()  # Shape: (num_memories,)
                
                # Get top-k indices
                top_k_indices = np.argsort(scores)[-top_k:][::-1]
                
                # Retrieve top-k records
                top_k_records = [longterm_records[idx] for idx in top_k_indices]
                retrieved_memories.append(top_k_records)
        
        return retrieved_memories

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
        enable_retrieval: bool = False,
        query_texts: Optional[List[str]] = None,
        retrieval_top_k: int = 3
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format memory contexts. Can combine recent memory with retrieved memory.
        
        Args:
            history_length (int): Maximum number of recent steps to retrieve
            obs_key (str): Key for observation in records
            action_key (str): Key for action in records
            enable_retrieval (bool): Whether to include retrieved long-term memories
            query_texts (Optional[List[str]]): Query texts for retrieval (required if enable_retrieval=True)
            retrieval_top_k (int): Number of memories to retrieve from long-term storage
            
        Returns:
            memory_contexts : List[str]
                A list of formatted memory strings for each environment
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment
        """
        memory_contexts, valid_lengths = [], []

        # Retrieve from long-term memory if enabled
        retrieved_memories = None
        if enable_retrieval and query_texts is not None:
            retrieved_memories = self.retrieve(
                query_texts, 
                top_k=retrieval_top_k,
                obs_key=obs_key,
                action_key=action_key
            )

        for env_idx in range(self.batch_size):
            # Recent memory (short-term)
            recent = list(self._recent_data[env_idx])[-history_length:]
            valid_len = len(recent)
            
            lines = []
            
            # Add retrieved long-term memories if available
            if retrieved_memories is not None and len(retrieved_memories[env_idx]) > 0:
                lines.append("=== Retrieved Relevant Memories ===")
                for j, rec in enumerate(retrieved_memories[env_idx]):
                    act = rec[action_key]
                    obs = rec[obs_key]
                    lines.append(
                        f"[Retrieved {j+1}: Observation: '{obs}', Action: '{act}']"
                    )
                lines.append("=== Recent Memory ===")
            
            # Add recent memories
            start_idx = len(self._recent_data[env_idx]) - valid_len
            for j, rec in enumerate(recent):
                step_num = start_idx + j + 1
                act = rec[action_key]
                obs = rec[obs_key]
                lines.append(
                    f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
                )

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return memory_contexts, valid_lengths