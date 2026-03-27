"""
Configuration Management Module - OHAIRE-V3 Behavior Coding System
"""
import os
import yaml
from dataclasses import dataclass
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

@dataclass
class BehaviorItem:
    name: str
    description: str
    keywords: List[str]

@dataclass
class BehaviorSubcategory:
    name: str
    behaviors: List[BehaviorItem]

@dataclass
class BehaviorCategory:
    name: str
    description: str
    subcategories: Dict[str, List[BehaviorItem]]

@dataclass
class InferenceConfig:
    mode: str  # 'qwen_api' or 'vllm'
    qwen_api_key: str
    qwen_model: str
    vllm_base_url: str
    vllm_model: str
    max_frames_per_video: int
    frame_interval: float

class ConfigManager:
    def __init__(self, config_dir: str = "prompts"):
        self.config_dir = config_dir
        self.behavioral_categories = self._load_behavioral_config()
        self.prompt_template = self._load_prompt_template()
        self.inference_config = self._load_inference_config()
    
    def _load_behavioral_config(self) -> Dict[str, BehaviorCategory]:
        """Load OHAIRE-V3 behavior configuration"""
        config_path = os.path.join(self.config_dir, "events_config.yaml")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        categories = {}
        for category_name, category_data in config['behavioral_categories'].items():
            subcategories = {}
            for subcat_name, behaviors_data in category_data['subcategories'].items():
                behavior_items = []
                for behavior_data in behaviors_data:
                    behavior_items.append(BehaviorItem(
                        name=behavior_data['name'],
                        description=behavior_data['description'],
                        keywords=behavior_data['keywords']
                    ))
                subcategories[subcat_name] = behavior_items
            
            categories[category_name] = BehaviorCategory(
                name=category_name,
                description=category_data['description'],
                subcategories=subcategories
            )
        
        return categories
    
    def _load_prompt_template(self) -> Dict[str, str]:
        """Load prompt template"""
        config_path = os.path.join(self.config_dir, "prompt_template.yaml")
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _load_inference_config(self) -> InferenceConfig:
        """Load inference configuration"""
        return InferenceConfig(
            mode=os.getenv('INFERENCE_MODE', 'qwen_api'),
            qwen_api_key=os.getenv('QWEN_API_KEY', ''),
            qwen_model=os.getenv('QWEN_MODEL', 'qwen-vl-max'),
            vllm_base_url=os.getenv('VLLM_BASE_URL', 'http://localhost:8000/v1'),
            vllm_model=os.getenv('VLLM_MODEL', 'qwen/Qwen2-VL-7B-Instruct'),
            max_frames_per_video=int(os.getenv('MAX_FRAMES_PER_VIDEO', '30')),
            frame_interval=float(os.getenv('FRAME_INTERVAL', '1.0'))
        )
    
    def get_behaviors_summary(self) -> str:
        """Generate behavior categories summary"""
        summary = []
        for category_name, category in self.behavioral_categories.items():
            summary.append(f"{category_name.upper()}: {category.description}")
            for subcat_name, behaviors in category.subcategories.items():
                behavior_names = [b.name for b in behaviors]
                summary.append(f"  - {subcat_name}: {', '.join(behavior_names)}")
        return "\n".join(summary)
    
    def get_user_prompt(self) -> str:
        """Get user prompt template"""
        return self.prompt_template['user_prompt_template']
    
    def get_system_prompt(self) -> str:
        """Get system prompt"""
        return self.prompt_template['system_prompt']
    
    def get_all_behavior_names(self) -> List[str]:
        """Get all behavior names list"""
        all_behaviors = []
        for category in self.behavioral_categories.values():
            for behaviors in category.subcategories.values():
                all_behaviors.extend([b.name for b in behaviors])
        return all_behaviors
