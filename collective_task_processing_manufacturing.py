# Helper: Gemini with fallback to nemotron_chat
def gemini_with_fallback(payload, email=None):
  """
  Try Gemini /ask_gemini, fallback to /nemotron_chat if error or bad response.
  """
  try:
    resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json=payload, timeout=config.REQUEST_TIMEOUT)
    if resp.status_code == 200:
      data = resp.json()
      # If email is provided, check for error in response
      if email and (email not in data or not data[email] or 'error' in str(data[email]).lower()):
        raise Exception("Gemini response error")
      return data
    else:
      raise Exception(f"Gemini status {resp.status_code}")
  except Exception as e:
    # Fallback to nemotron_chat
    try:
      resp2 = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat", json=payload, timeout=config.REQUEST_TIMEOUT)
      if resp2.status_code == 200:
        return resp2.json()
      else:
        logger.error(f"Nemotron fallback failed: {resp2.status_code} {resp2.text}")
    except Exception as e2:
      logger.error(f"Both Gemini and Nemotron failed: {e} | {e2}")
    return {email: "[AI unavailable]"} if email else {"error": "AI unavailable"}
import re
import os 
import io
import ast
import json 
import math 
import time
import uuid
import uvicorn
import asyncio
import requests 
import logging
from collections import defaultdict
import xml.etree.ElementTree as ET
from xml.dom import minidom
from typing import Optional, Dict, Any
from functools import wraps

from fastapi import FastAPI,File,UploadFile,Request,Form, HTTPException
from fastapi.responses import HTMLResponse,RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates 
from pydantic import BaseModel, validator, Field
from itertools import count
from concurrent.futures import ThreadPoolExecutor

# Configure structured logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============ ROBOT SYSTEM CONFIGURATION ============
class RobotSystemConfig:
    """Centralized configuration for robot design system."""
    THREAD_POOL_WORKERS = 6
    REQUEST_TIMEOUT = 30  # seconds
    REQUEST_MAX_RETRIES = 2
    RETRY_BACKOFF = 1.5
    
    # Component selection thresholds
    COMPONENT_QUALITY_THRESHOLD = 0.75
    SEMANTIC_SIMILARITY_THRESHOLD = 0.85
    
    # Cache settings (optional - can be extended)
    CACHE_TTL = 3600  # seconds

config = RobotSystemConfig()

# ============ TOKEN USAGE TRACKER ============
import threading

class TokenUsageTracker:
    """Thread-safe tracker for AI token consumption — global, per-model, and per-account."""
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0
            self.total_calls = 0
            self.cache_hits = 0
            self.per_model: dict = {}   # {model: {prompt_tokens, completion_tokens, calls}}
            self.per_account: dict = {} # {email: {prompt_tokens, completion_tokens, calls, cache_hits}}

    def _init_model(self, model: str):
        if model not in self.per_model:
            self.per_model[model] = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    def _init_account(self, email: str):
        if email not in self.per_account:
            self.per_account[email] = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cache_hits": 0}

    def record(self, prompt_tokens: int, completion_tokens: int, model: str = "nemotron", email: str = None):
        with self._lock:
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_calls += 1
            self._init_model(model)
            self.per_model[model]["prompt_tokens"] += prompt_tokens
            self.per_model[model]["completion_tokens"] += completion_tokens
            self.per_model[model]["calls"] += 1
            if email:
                self._init_account(email)
                self.per_account[email]["prompt_tokens"] += prompt_tokens
                self.per_account[email]["completion_tokens"] += completion_tokens
                self.per_account[email]["calls"] += 1
        logger.info(
            f"[token_tracker] account={email or 'unknown'} model={model} "
            f"prompt={prompt_tokens} completion={completion_tokens} | "
            f"global_total prompt={self.total_prompt_tokens} completion={self.total_completion_tokens} calls={self.total_calls}"
        )

    def record_cache_hit(self, email: str = None):
        with self._lock:
            self.cache_hits += 1
            if email:
                self._init_account(email)
                self.per_account[email]["cache_hits"] += 1

    def estimate_tokens(self, text: str) -> int:
        """Rough token estimate: ~4 chars per token (GPT/Nemotron convention)."""
        return max(1, len(str(text)) // 4)

    def summary(self, email: str = None) -> dict:
        with self._lock:
            if email:
                acct = dict(self.per_account.get(email, {}))
                acct["total_tokens"] = acct.get("prompt_tokens", 0) + acct.get("completion_tokens", 0)
                return {"account": email, **acct}
            return {
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
                "total_ai_calls": self.total_calls,
                "cache_hits_skipped": self.cache_hits,
                "per_model": dict(self.per_model),
                "per_account": dict(self.per_account),
            }

token_tracker = TokenUsageTracker()
# =============================================

app = FastAPI()

# ============ PRODUCTION CONFIG ============
# Request timeout and retry settings
# Configuration is now in RobotSystemConfig - see above
SERVICE_URLS = {
    'storage': 'http://192.168.50.247:9060',
    'gemini': 'http://192.168.50.247:9886',
    'semantic_match': 'http://192.168.50.4:8466',
    'component_extract': 'http://192.168.50.161:4972',
    'mcu_db': 'http://192.168.50.247:5978',
    'node_store': 'http://192.168.50.247:8774',
    'component_request': 'http://192.168.50.4:7795',
    'llm_helper': 'http://192.168.50.4:8332',
    'search_service': 'http://192.168.50.247:9767',
    'restart_service': 'http://192.168.50.247:5987',
}

# Thread pool for async offload (initialized from config)
executor = ThreadPoolExecutor(
    max_workers=config.THREAD_POOL_WORKERS,
    thread_name_prefix='robot_worker_'
)

# Custom Exceptions
class RobotDesignError(Exception):
    """Base exception for robot design system."""
    pass

class ServiceUnavailableError(RobotDesignError):
    """Raised when a downstream service is unavailable or times out."""
    pass

class ValidationError(RobotDesignError):
    """Raised when input validation fails."""
    pass

class ComponentSelectionError(RobotDesignError):
    """Raised when component selection logic fails."""
    pass

# Request wrapper with timeout and retry
def request_with_retry(method, url, **kwargs):
    """Execute HTTP request with timeout and exponential backoff retry."""
    if 'timeout' not in kwargs:
        kwargs['timeout'] = config.REQUEST_TIMEOUT
    
    last_exception = None
    for attempt in range(config.REQUEST_MAX_RETRIES + 1):
        try:
            if method.lower() == 'get':
                return requests.get(url, **kwargs)
            elif method.lower() == 'post':
                return requests.post(url, **kwargs)
            else:
                raise ValueError(f"Unsupported method: {method}")
        except (requests.Timeout, requests.ConnectionError, requests.RequestException) as e:
            last_exception = e
            if attempt < config.REQUEST_MAX_RETRIES:
                wait_time = config.RETRY_BACKOFF ** attempt
                logger.warning(f"Request failed (attempt {attempt+1}/{config.REQUEST_MAX_RETRIES+1}): {e}. Retrying in {wait_time}s")
                time.sleep(wait_time)
            else:
                logger.error(f"Request failed after {config.REQUEST_MAX_RETRIES + 1} attempts: {e}")
    
    raise ServiceUnavailableError(f"Service unavailable after {config.REQUEST_MAX_RETRIES + 1} retries: {last_exception}")

# Safe JSON parsing
def safe_parse_json(text, default=None):
    """Safely parse JSON from text, extract from markdown blocks if needed."""
    if not text:
        return default
    
    try:
        # Try direct parse
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try markdown code block
    try:
        match = re.search(r'```(?:json)?\s*({.*?})\s*```', text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
    except json.JSONDecodeError:
        pass
    
    # Try extracting balanced braces
    try:
        match = re.search(r'(\{.*\})', text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
    except json.JSONDecodeError:
        pass
    
    logger.warning(f"Could not parse JSON from text: {text[:100]}...")
    return default

# Pydantic Models for Input Validation
class GenerateMotionNodeRequest(BaseModel):
    email: str = Field(..., min_length=1, description="User email")
    project_name: str = Field(..., min_length=1, description="Project name")
    requirement: str = Field(..., min_length=1, description="Motion requirement")
    
    @validator('email')
    def validate_email(cls, v):
        if '@' not in v:
            raise ValueError('Invalid email format')
        return v

class GenerateNavNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)

class GenerateSensorNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)

class GenerateVisionNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    requirement: str = Field(..., min_length=1)

class GenerateComputerNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    requirement: str = Field(..., min_length=1)

class GenerateCommunicationNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    requirement: str = Field(..., min_length=1)

class GenerateMCUNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    requirement: str = Field(..., min_length=1)

class GenerateSoftwareNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)

class GenerateAudioNodeRequest(BaseModel):
    email: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    requirement: str = Field(..., min_length=1)

# In-memory task storage
tasks = {}
store_found = {}
store_found['status'] = False
Optimized_selection = {} #Getting the optimize selection data  
storeselect_sensor = {} #Store the selected sensor data for optimize the robot sensory based on requirement 
recon_pinmap = {} 
gpio_protocolmap = {} 
subcategory_sensor = {}  
storeselect_navigation = {}
subcategory_navigation = {}
request_locks = defaultdict(asyncio.Lock)


def get_project_lock(email, project_name):
  return request_locks[f"{email}:{project_name}"]


async def run_async_chain_in_worker(async_fn, *args, **kwargs):
  """Run an async workflow in a worker thread to avoid blocking the main event loop."""
  loop = asyncio.get_event_loop()
  return await loop.run_in_executor(executor, lambda: asyncio.run(async_fn(*args, **kwargs)))


def pinmapdata(pinsnum,elementmap, pin_name=None):
     match = re.match(r"(ADC|USART|UART|I2C|I2S|SPI|CAN|TIM|GPIO)(\d*)_?(.+)?",elementmap)
     if match:
          periph_type = match.group(1)
          if periph_type == "USART": periph_type = "UART" # Normalize USART to UART
          periph_num = match.group(2) or ""
          signal = match.group(3) or ""
          full_name = periph_type + periph_num
          
          if periph_type not in gpio_protocolmap:
              gpio_protocolmap[periph_type] = {}
          
          if full_name not in gpio_protocolmap[periph_type]:
              gpio_protocolmap[periph_type][full_name] = {}
          
          # Use pin_name to differentiate generic GPIO functions
          key = elementmap
          if periph_type == "GPIO" and pin_name:
              key = f"{pin_name}_GPIO"

          if signal != "SMBA":
              gpio_protocolmap[periph_type][full_name][key] = pinsnum
def clean_json_string(json_str: str) -> str:
    """
    Attempt to clean malformed JSON:
    - Remove trailing commas
    - Convert single quotes to double quotes
    - Remove invalid control characters
    """
    # Remove trailing commas
    json_str = re.sub(r",\s*([}\]])", r"\1", json_str)

    # Replace single quotes with double quotes (carefully)
    if "'" in json_str and '"' not in json_str:
        json_str = json_str.replace("'", '"')

    return json_str.strip()


def extract_json_blocks(text: str):
    """
    Extract possible JSON blocks from text.
    Supports:
    - Raw JSON
    - Markdown ```json blocks
    - Nested JSON
    """
    json_candidates = []


    # 1️⃣ Extract from markdown blocks
    markdown_blocks = re.findall(r"```json(.*?)```", text, re.DOTALL)
    json_candidates.extend(markdown_blocks)

    # 2️⃣ Extract all bracket-balanced blocks
    stack = []
    start_idx = None

    for i, char in enumerate(text):
        if char == "{":
            if not stack:
                start_idx = i
            stack.append(char)
        elif char == "}":
            if stack:
                stack.pop()
                if not stack and start_idx is not None:
                    json_candidates.append(text[start_idx:i+1])

    return json_candidates


def parse_json_candidates(candidates):
    """
    Try parsing each candidate safely.
    """
    parsed_objects = []

    for candidate in candidates:
        cleaned = clean_json_string(candidate)

        # Try strict JSON
        try:
            parsed_objects.append(json.loads(cleaned))
            continue
        except:
            pass

        # Try Python literal eval (handles single quotes etc.)
        try:
            parsed_objects.append(ast.literal_eval(cleaned))
        except:
            continue

    return parsed_objects


def extract_json_from_text(text: str):
    candidates = extract_json_blocks(text)
    return parse_json_candidates(candidates)


def get_optimized_quantity_limits(reqoptimized):
    """Return the maximum requested quantity per component across selected categories."""
    quantity_limits = {}
    total_servo_quantity = 0
    for category in [
        "Motion_system",
        "Sensors",
        "Vision_system",
        "Navigation_system",
        "Communication_system",
        "Audio_system",
    ]:
        for comp_name, comp_data in reqoptimized.get(category, {}).items():
            base_name = comp_name.split('.')[0].strip()
            try:
                qty = int(comp_data.get("Quantity", 1) or 1)
            except Exception:
                qty = 1
            quantity_limits[base_name] = max(quantity_limits.get(base_name, 0), qty)
            # Count servos
            if "servo" in comp_name.lower():
                total_servo_quantity += qty
    # Calculate required servo multiplexers
    if total_servo_quantity > 0:
        multiplexers_needed = math.ceil(total_servo_quantity / 12)
        quantity_limits["PCA9685_12Channel_PWM"] = multiplexers_needed
    return quantity_limits


def cleanup_overquantity_nodes(drawflow_payload, reqoptimized, mapkeymodel=None):
    """Remove nodes if more nodes exist than the requested optimized quantity."""
    nodes = drawflow_payload["drawflow"]["Home"]["data"]
    quantity_limits = get_optimized_quantity_limits(reqoptimized)
    nodes_by_base = {}

    for node_id, node in list(nodes.items()):
        node_name = str(node.get("name", ""))
        base_name = node_name.rsplit("_", 1)[0].strip()
        if base_name in quantity_limits:
            nodes_by_base.setdefault(base_name, []).append(node_id)

    removed_ids = set()
    for base_name, node_ids in nodes_by_base.items():
        max_qty = quantity_limits.get(base_name, 0)
        if len(node_ids) > max_qty:
            for rid in sorted(node_ids, key=lambda x: int(x))[max_qty:]:
                removed_ids.add(rid)

    for rid in removed_ids:
        node_name = nodes[rid].get("name")
        print(f"Pruning extra node for {node_name} (ID: {rid}) beyond requested quantity")
        for other_node in nodes.values():
            for inp in other_node.get("inputs", {}).values():
                inp["connections"] = [c for c in inp.get("connections", []) if str(c.get("node")) != str(rid)]
            for outp in other_node.get("outputs", {}).values():
                outp["connections"] = [c for c in outp.get("connections", []) if str(c.get("node")) != str(rid)]
        del nodes[rid]

    if mapkeymodel is not None:
        for key, value in list(mapkeymodel.items()):
            if str(value) in removed_ids:
                del mapkeymodel[key]

    return removed_ids
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>.
     # Algorithm to select the motion of joint based on the kinematic data and physics calculation to choose the right components for the robot and each joint movement 

def AI_count_component(email,requirement,catego,comp):
      try:
         dataanalytic = {"email":email,"command":"From this requirement "+requirement+" how many "+catego+" of "+comp+" required  answer in digit number no text"}
         llama = requests.post(f"{SERVICE_URLS['component_request']}/components_request",json=dataanalytic).json() 
         print("Number of component require: ",comp,llama[email])       
         return llama[email]
      except:
         print("Error request AI server")  
def AI_description_structure_robot(email,requirement):
       try:
           dataanalytic = {"email":email,"command":"From this  requirement of this robot '"+requirement+"' what this robot structure look like if not include propulsion only manipulators or legs in living organism or just came up with the industrial efficient design answer just 1 living organism or industrial design term for robot with reasonable to task"}
           llama = requests.post(f"{SERVICE_URLS['component_request']}/components_request",json=dataanalytic).json() 
           print("Number of joint require: ",llama[email])       
       except:
            print("Error request AI server")  
       return {"description": llama[email]} 

def AI_counting_joints(email,requirement):
       try:
           dataanalytic = {"email":email,"command":"From this  description of this robot '"+requirement+"' counting the number of joints answer in digit number no text"}
           llama = requests.post(f"{SERVICE_URLS['component_request']}/components_request",json=dataanalytic).json() 
           print("Number of joint require: ",llama[email])       
       except:
            print("Error request AI server")  
       return {"joints": llama[email]} 
peripheral_map = {
    "UART": defaultdict(lambda: defaultdict(list)),
    "USART": defaultdict(lambda: defaultdict(list)),
    "I2C": defaultdict(lambda: defaultdict(list)),
    "SPI": defaultdict(lambda: defaultdict(list)),
    "CAN": defaultdict(lambda: defaultdict(list)),
}
def mcus_pinsmapping_processing(email,project_name,peripheral_map,mcusautoselect):
   mainbody = mcusautoselect[email][project_name]  #Getting the main body mcus 
   mcus_name = list(mainbody)[0] #Getting mcus file name 
   inner_mcus = list(mainbody[mcus_name])[0]  #Getting the structure of the selected microcontroller 
   struct_mcus = mainbody[mcus_name][inner_mcus] 
   packagename = list(struct_mcus)[0] #Outer shell structure 
   bodystruct = list(struct_mcus[packagename]) 
   hashing_pinmap = struct_mcus[packagename] 
   print("Chip package: ",packagename) 
   print(bodystruct)
   for pin_h in bodystruct:
       #print(hashing_pinmap[pin_h])
    pin_data = hashing_pinmap[pin_h]
    for pin_number, content in pin_data.items():

        if "I/O" not in content:
            continue

        io_block = content["I/O"]

        # Normalize to list (some are dict)
        if isinstance(io_block, dict):
            io_block = [io_block]

        for entry in io_block:
            if "@Name" not in entry:
                continue

            alt_name = entry["@Name"]

            # Match only communication peripherals
            match = re.match(r"(USART|UART|I2C|SPI|CAN)(\d*)_(.+)", alt_name)
            if match:
                periph_type = match.group(1)
                periph_num = match.group(2)
                signal = match.group(3)

                full_name = periph_type + periph_num

                peripheral_map[periph_type][full_name][signal].append({
                    "pin_name": pin_h,
                    "pin_number": pin_number,
                    "alt_function": alt_name
                })


def get_mcu_servo_pwm_pins(mcusautoselect, email, project_name):
    """
    Extract MCU pins that expose TIM/PWM channels suitable for hobby servo control.
    Accepts either a flattened project payload or a full response nested under email/project_name.
    """
    normalized = mcusautoselect
    if (
        not isinstance(normalized, dict)
        or email not in normalized
        or project_name not in normalized[email]
    ):
        normalized = {email: {project_name: mcusautoselect}}

    mainbody = normalized[email][project_name]
    mcus_name = list(mainbody)[0]
    inner_mcus = list(mainbody[mcus_name])[0]
    struct_mcus = mainbody[mcus_name][inner_mcus]
    packagename = list(struct_mcus)[0]
    hashing_pinmap = struct_mcus[packagename]

    available_pwm_pins = {}
    for pin_h, pin_data in hashing_pinmap.items():
        for pin_number, content in pin_data.items():
            io_block = content.get("I/O")
            if not io_block:
                continue
            if isinstance(io_block, dict):
                io_block = [io_block]

            for entry in io_block:
                alt_name = entry.get("@Name")
                if not alt_name:
                    continue

                if re.match(r"TIM\d+_CH\d+", alt_name, re.IGNORECASE) or "PWM" in alt_name.upper():
                    available_pwm_pins.setdefault(pin_h, []).append({
                        "pin_number": pin_number,
                        "alt_function": alt_name,
                    })

    return available_pwm_pins

def deep_convert(d):
    if isinstance(d, defaultdict):
        d = {k: deep_convert(v) for k, v in d.items()}
    elif isinstance(d, dict):
        d = {k: deep_convert(v) for k, v in d.items()}
    return d

def communication_mcus_protocol(mcus_struct,innername,packagename):
   for lc in list(mcus_struct[innername][packagename]):
       #print(lc,mcus_struct[innername][packagename][lc])
       pinsnum = list(mcus_struct[innername][packagename][lc])[0]
       #print("Get pin type: ",pinsnum)
       pinfunc = list(mcus_struct[innername][packagename][lc][pinsnum])[0]
       inner_pinfunc  = mcus_struct[innername][packagename][lc][pinsnum][pinfunc]
       typeof_data = str(type(inner_pinfunc)).split("<class ")[1].split(">")[0]      
       try:
         if typeof_data == "'list'":
            for cle in inner_pinfunc:
                 if lc not in list(recon_pinmap):  
                     recon_pinmap[lc] = [cle['@Name']]
                     pinmapdata(lc,cle["@Name"])
                     #match = re.match(r"(USART|UART|I2C|SPI|CAN)(\d*)_(.+)",cle["@Name"])
                     #print(match)
                 if lc in list(recon_pinmap):
                     recon_pinmap[lc].append(cle['@Name']) 
                     pinmapdata(lc,cle["@Name"])
                     #match = re.match(r"(USART|UART|I2C|SPI|CAN)(\d*)_(.+)",cle["@Name"]) 
                     #print(match)
         if typeof_data == "'dict'":
            recon_pinmap[lc] = inner_pinfunc
       except:
          print("Error append data into the dictinary form")
async def Computer_functional_system_require(payload_data):
    email = payload_data.get('email')
    project_name = payload_data.get('project_name')
    drawflow_payload = {"drawflow":{"Home":{"data":{}}}} #store the draflow payloa data 
    sensors_on_mux = [] # Track sensors connected to I2C MUX to avoid duplicate mapping
    store_nodeid = {} #store the node id and node component 
    store_nodeid_reverse = {} #store the node id and node component in reverse for easy lookup
    reference_invert = {"USB":"Serial"}
    store_manipulator_id = {} #Getting the number of the servo manipulator to store here 
    store_mcusgoupmanipulator = {} #Store the group of the mcus on the manipulator and gripper
    terrain_servos_generated = False # Flag to generate terrain servos only once
    # Node positioning categories
    category_x = {
        "Motion_system": 0,
        "Sensors": 400,
        "Navigation_system": 800,
        "Vision_system": 1200,
        "Audio_system": 1600,
        "Communication_system": 2000,
        "mcus_node": 2400,
        "SBC_node": 2800,
    }
    y_positions = defaultdict(int)
    
    #print("Select the node component: ",reqautoselect)
    # Communication protocol mapping to node input slots for each component in the list here mapping into the server for the json gpio input output component update 
    commu_mapnode = {
      "SBC_node": 
      { 
        "input":{ 
        "Serial":"input_1", 
        "Camera": "input_2", 
        "UART": "input_3", 
        "GPIO": "input_4",
         "I2C": "input_5", 
         "SPI": "input_6",
         "CSI":"input_7",
         "I2S":"input_8",
        
         }, 
         "output":{ 
          "Logic_control":"output_1" 
          } 
          }, 
        "mcus_node": 
        { 
         "input":{ 
           #"Serial":"input_1",
           "UART": "input_1", 
           "Servo": "input_2", 
           "PWM": "input_3", 
           "Digital": "input_4", 
           "DAC": "input_5", 
           "Analog": "input_6", 
            "I2C": "input_7", 
            "CAN": "input_8", 
            "SPI": "input_9"
          
           },
          "output":{ 
            "Serial":"output_1",
            "PWM":"output_2"
            } 
            }, 
        "Servo_multiplexer": { 
          "output": { 
            "I2C": "output_1",
            "VCC": "output_3", 
            "GND": "output_3", 
            "PWM": "output_4" 
            }, 
            "input": { 
              "OE": "input_1",
              "PWM": "input_2" 
              } }, 
        "I2C_multiplexer": {
          "input": {
            "I2C": "input_1"
          },
          "output": {
            "I2C": "output_1"
          }
        },
        "DC_motor_driver":{ 
          "input": { 
            "VCC": "input_1",
            "GND": "input_2" 
          }, 
          "output": { 
            "PWM": "output_1", 
            "Digital": "output_2",
            "Motor_A": "output_3", 
            "Motor_B": "output_4" 
            } 
          }, 
        "Stepper_motor_driver": { 
          "input": { 
            "VCC": "input_1", 
            "GND": "input_2"
          }, 
          "output": { 
            "Digital": "output_1", 
            "Digital_2": "output_2",
            "Digital_3": "output_3",
            "Coil_A": "output_4", 
            "Coil_B": "output_5" 
            } }, 
        "BLDC_motor_driver": { 
          "input": { 
            "VCC": "input_1", 
            "GND": "input_2"
           }, 
           "output": { 
            "PWM": "output_1",
            "Phase_U": "output_2", 
            "Phase_V": "output_3",
            "Phase_W": "output_4", 
            "Telemetry": "output_5"
             } }, 
         "Flight_controller": { 
          "input": { 
            "IMU": "input_1", 
            "GPS": "input_2", 
            "PWM": "input_3", 
            "RC_Input": "input_4" 
            }, 
         "output": { 
          "UART": "output_1", 
          "Telemetry": "output_2",
          "PWM": "output_3"
          } 
          }, 
       "ESC_electronics_speed_controller": { 
        "output": { 
          "PWM": "output_1",
          "Phase_V": "output_2",
          "Phase_W": "output_3",
          "RPM_Feedback": "output_4" 
         }, 
         "input": { 
          "PWM": "input_1", 
          "VBAT": "input_2", 
          "GND": "input_3" }
        }, 
      "servo_motor": { 
       "input": { 
        "PWM": "input_1", 
        "VCC": "input_2", 
        "GND": "input_3" 
        }, 
        "output": { 
          "Angle": "output_1"
           }
        },
       "USB_camera": {
        "input": {
          "camera_detection": "input_1",
          "VCC": "input_2",
          "GND": "input_3"
        },
        "output": {
          "Serial": "output_1"
        }
       },
       "CSI_camera": {
        "input": {
          "camera_detection": "input_1",
          "VCC": "input_2",
          "GND": "input_3"
        },
        "output": {
          "CSI": "output_1"
        }
       },
       "LIDAR": {
        "input": {
          "scan_cmd": "input_1",
          "VCC": "input_2",
          "GND": "input_3"
        },
        "output": {
          "cloud_point": "output_1",
          "Serial": "output_2"
        }
       },
       "GPS": {
        "input": {
          "VCC": "input_1",
          "GND": "input_2"
        },
        "output": {
          "nmea_data": "output_1",
          "UART": "output_2"
        }
       },
       "Ultrasonic_sensor": {
        "input": {
          "trigger": "input_1",
          "VCC": "input_2",
          "GND": "input_3"
        },
        "output": {
          "Digital": "output_1"
        }
       },
       "navigation_input": {
        "input": {
          "waypoints": "input_1",
          "map_data": "input_2"
        },
        "output": {
          "navigation_status": "output_1",
          "target_pose": "output_2"
        }
       },
       "stepper_motor": {
        "input": { 
          "Coil_A": "input_1", 
          "Coil_B": "input_2" 
        }, 
        "output": { 
          "Position": "output_1" 
          }
       },
       "IMU": {
        "input": {
          "VCC": "input_1",
          "GND": "input_2"
        },
        "output": {
          "I2C": "output_1",
          "gyro": "output_2",
          "mag": "output_3"
        }
       },
       "Distance_sensor": {
        "input": {
          "VCC": "input_1",
          "GND": "input_2"
        },
        "output": {
          "Analog": "output_1"
        }
       },
       "Force_sensor": {
        "input": {
          "VCC": "input_1",
          "GND": "input_2"
        },
        "output": {
          "Analog": "output_1"
        }
       },
       "Proximity_sensor": {
        "input": {
          "VCC": "input_1",
          "GND": "input_2"
        },
        "output": {
          "Digital": "output_1"
        }
       },
       "Encoder": {
        "input": {
          "VCC": "input_1",
          "GND": "input_2"
        },
        "output": {
          "Digital": "output_1",
          "Digital_2": "output_2"
        }
       },
      "dc_motor": { 
        "output": { 
          "PWM": "input_1", 
          "PWM": "input_2" 
          }, 
        "input": { 
          "Rotation": "output_1" 
          }
     }, 
        "bldc_motor": { 
          "output": { 
            "PWM": "input_1", 
            "PWM": "input_2", 
            "PWM": "input_3" 
          }, 
         "input": { 
          "RPM": "output_1" 
          } 
        }, 
        "Duct_fan_thruster": 
        { "output": { 
          "PWM": "output_1", 
          "VCC": "output_2", 
          "GND": "output_3" 
          }, 
        "input": { 
          "PWM": "input_1" 
          } 
        }, 
      "Cellular_LTE":{
           "input":{
                "VCC":"input_1",
                "GND":"input_2",
                "Antenna":"input_3"
           },
           "output":{
                "Serial":"output_1"
           }   
      },
      "Micro_jet_engine": { 
        "input": { 
          "Fuel": "input_1", 
          "Ignition": "input_2", 
          "PWM": "input_3" }, 
        "output": { 
          "Thrust": "output_1" 
          } 
        },
        "Audio_amplifier": {
          "input": { "VCC": "input_1", "GND": "input_2", "Analog": "input_3" },
          "output": { "Speaker+": "output_1", "Speaker-": "output_2" }
        },
        "USB_sound_card": {
          "input": { "Analog": "input_1" },
          "output": { "Serial": "output_1", "I2S": "output_3", "Analog": "output_2" }
        },
        "Microphone": {
          "input": { "VCC": "input_1", "GND": "input_2" },
          "output": { "Analog": "output_1" }
        },
        "Speaker": {
          "input": { "In+": "input_1", "In-": "input_2" },
          "output": { "Audio_Status": "output_1" }
        }
      }
    matching_groupdata = {
                          "SBC_node": {
                               "mcus_node": {"communication": "Serial"},
                               "Servo_multiplexer": {"communication": "I2C"},
                               "Flight_controller": {"communication": "UART"}
                          },

                         "mcus_node": {
                              "Servo_multiplexer": {"communication": "I2C"},
                              "DC_motor_driver": {"communication": "PWM"},
                              "Stepper_motor_driver": {"communication": "STEP_DIR"},
                              "BLDC_motor_driver": {"communication": "PWM"},
                              "servo_motor": {"communication": "PWM"},
                              "Flight_controller": {"communication": "UART"}
                          },

                          "Flight_controller": {
                                  
                              "mcus_node": {"communication": "UART"},
                              "SBC_node": {"communication": "UART"}
                          },

                          "Servo_multiplexer": {
                              "mcus_node": {"communication": "I2C"},
                              "SBC_node": {"communication": "I2C"}
                          },
                            "I2C_multiplexer": {
                              "mcus_node": {"communication": "I2C"},
                              "SBC_node": {"communication": "I2C"}
                            },
                          
                          "DC_motor_driver": {
                               "mcus_node": {"communication": "PWM"},
                               "SBC_node": {"communication": "PWM"}
                          },

                          "Stepper_motor_driver": {
                                "mcus_node": {"communication": "PWM"},
                                "SBC_node": {"communication": "PWM"}
                          },
                          "BLDC_motor_driver": {
                                "mcus_node": {"communication": "PWM"},
                                "SBC_node": {"communication": "PWM"}
                          },

                         "ESC_electronics_speed_controller": {
                                "Flight_controller":{"communication":"PWM"}
                          },
                          "Duct_fan_thruster": {
                               "ESC_electronics_speed_controller": {"communication": "PWM"}
                          },
                           "Micro_jet_engine": {
                              "ESC_electronics_speed_controller": {"communication": "PWM"}
                            },

                           "USB_camera": {
                               "SBC_node": {"communication": "Serial"}
                           },
                           "CSI_camera": {
                               "SBC_node": {"communication": "CSI"}
                           },
                           "LIDAR": {
                               "SBC_node": {"communication": "Serial"}
                           },
                            "IMU": {
                                "mcus_node": {"communication": "I2C"},
                                "SBC_node": {"communication": "I2C"}
                            },
                            "Distance_sensor": {
                                "mcus_node": {"communication": "Analog"}
                            },
                            "Force_sensor": {
                                "mcus_node": {"communication": "Analog"}
                            },
                            "Proximity_sensor": {
                                "mcus_node": {"communication": "Digital"}
                            },
                             "Encoder": {
                                "mcus_node": {"communication": "I2C"}
                            },
                           "GPS": {
                               "SBC_node": {"communication": "UART"}
                           },
                           "Ultrasonic_sensor": {
                               "mcus_node": {"communication": "Digital"}
                           },
                           "navigation_input": {
                               "SBC_node": {"communication": "Serial"}
                           },
                            "Audio_amplifier": {
                                "USB_sound_card": {"communication": "Analog"}
                            },
                            "USB_sound_card": {
                                "SBC_node": {"communication": "Serial"}
                            },
                            "Microphone": {
                                "USB_sound_card": {"communication": "Analog"}
                            },
                            "Speaker": {
                                "Audio_amplifier": {"communication": "Analog"}
                            }
                          }       
    mapnode_list = list(commu_mapnode) #Getting the lists of the class from the commu mapnode json 
    print("List class compnode: ",mapnode_list)   
    def node_structure(id,name,Class,html,pos_x,pos_y):
             #print("Generate the SBC node generator")
             dynamic_html = html.replace("{{name}}", str(name))
             datanodestruct ={
             "id": id,
             "name":name,
             "data": {},
             "class": Class,
             "html": dynamic_html,
             "typenode": False,
             "inputs": {},
             "outputs": {},
             "pos_x": pos_x,
             "pos_y": pos_y
             } 
             #Loop adding data into the node from the input data             
             numinputs =  commu_mapnode[Class]["input"] #Getting the commu map node of the input 
             numoutputs = commu_mapnode[Class]["output"] #Getting the commu map node of the output 
             #print(numinputs,numoutputs)

             for inp in range(0,len(numinputs)):
                  pininput = "input_"+str(inp+1) #Getting the input pin number 
                  datanodestruct["inputs"][pininput] = {"connections": []} #Adding the input pin into the node structure
             for outp in range(0,len(numoutputs)):
                  pinoutput = "output_"+str(outp+1) #Getting the output pin number 
                  datanodestruct["outputs"][pinoutput] = {"connections": []} #Adding the output pin into the node structure
                             
             return datanodestruct
    #Loading the request of the optimized selection for the node content to display the node connection function 
    
    complistselected = requests.get("http://192.168.50.247:9060/get_optimize_select").json()[email][project_name]  #Getting the list components selected by the email and project_name
    main_component_selected = requests.get("http://192.168.50.247:9060/total_selected").json()[email][project_name] #Getting the total selected data  
    #Post group 
    #http://192.168.50.247:9060/store_group_component #update the group of the component selection 
    #Store class 
    #http://192.168.50.247:9060/store_classcomps  #Getting the class components store data 

    #SBC and mcus detected in the list of the microcontroller updated group of the components 
    #print("Get the main component: ",main_component_selected)    
    print("--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
    if "Single_Board_computer" in list(main_component_selected): #Getting the computer node 
      print("SBC file name: ", main_component_selected["Single_Board_computer"])
      # Define the right-to-left category order (Actuators to SBC)
      category_order = [
        "Actuators",
        "Motion_system",
        "Communication_system",
        "Navigation_system",
        "Sensors",
        "Microcontroller",
        "Audio_system",
        "Vision_system",
        "Single_Board_computer"
      ]
      # Place SBC at the rightmost position
      sbc_x = 200 + 350 * (len(category_order) - 1)
      nodestruct_resp = node_structure(
        1,
        main_component_selected["Single_Board_computer"] + "_1",
        "SBC_node",
        mapping_node["Single_Board_computer"]["SBC_node"],
        sbc_x,
        200
      )
      print("Node structure respnse: ", nodestruct_resp)
      drawflow_payload["drawflow"]["Home"]["data"]["1"] = nodestruct_resp #Restore the node structure of the single board computer
    print("--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")            
    if "Microcontroller" in list(main_component_selected):
        print("MCUS file name: ", main_component_selected["Microcontroller"])
        # Generate the microcontroller node in drawflow
        node_id = 2  # max(existing_ids) + 1
        node_name = main_component_selected["Microcontroller"] + "_" + str(node_id)
        # Use category_order to determine the correct x position for the microcontroller node
        category_order = [
            "Actuators",
            "Motion_system",
            "Communication_system",
            "Navigation_system",
            "Sensors",
            "Microcontroller",
            "Audio_system",
            "Vision_system",
            "Single_Board_computer"
        ]
        if "Microcontroller" in category_order:
            pos_x = 200 + 350 * category_order.index("Microcontroller")
        else:
            pos_x = 350
        pos_y = 200
        #print(f"Creating node: id={node_id}, name={node_name}, class={compclassdat}, pos=({pos_x},{pos_y})")
        nodestruct_resp = node_structure(
            node_id,
            node_name,
            "mcus_node",
            mapping_node["Microcontroller"]["mcus"],
            pos_x,
            pos_y
        )
        #print("Node structure respnse: ", nodestruct_resp)
        drawflow_payload["drawflow"]["Home"]["data"][str(node_id)] = nodestruct_resp
        store_nodeid[node_id] = main_component_selected["Microcontroller"]
    print("--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
    for comp in complistselected:
      #print("Component selected: ",comp)
      # Category to commu_mapnode mapping for selected components
      category_commu_mapnode = {
        "Motion_system": [
          "Servo_multiplexer", "DC_motor_driver", "Stepper_motor_driver", "BLDC_motor_driver",
          "ESC_electronics_speed_controller", "Duct_fan_thruster", "Micro_jet_engine",
          "servo_motor", "stepper_motor", "dc_motor", "bldc_motor", "Encoder"
        ],
        "Navigation_system": [
          "navigation_input", "GPS", "IMU", "LIDAR"
        ],
        "Sensors": [
          "IMU", "Distance_sensor", "Force_sensor", "Proximity_sensor", "Encoder", "Ultrasonic_sensor", "LIDAR"
        ],
        "Vision_system": [
          "USB_camera", "CSI_camera"
        ],
        "Communication_system": [
          "Cellular_LTE"
        ],
        "Sofware": [
          "SBC_node"
        ],
        "Audio_system": [
          "Audio_amplifier", "USB_sound_card", "Microphone", "Speaker"
        ]
      }
      #print("Category to commu_mapnode mapping:",comp,complistselected[comp],complistselected[comp]) #Getting the file name category of the component node 
       
      
      if comp != "Sofware":
        store_local_servoclass = {}
        class_components = {}   
        store_manipulatornode = {} #Getting the group of the manipulator node   
        # Define the right-to-left category order (Actuators to SBC)
        category_order = [
          "Actuators",
          "Motion_system",
          "Communication_system",
          "Navigation_system",
          "Sensors",
          "Microcontroller",
          "Audio_system",
          "Vision_system",
          "Single_Board_computer"
        ]
        # Compute the x position for this category (rightmost is SBC)
        if comp in category_order:
          comp_x = 200 + 350 * category_order.index(comp)
        else:
          comp_x = 200 + 350 * (len(category_order) + list(complistselected).index(comp))
        getclass = requests.get("http://192.168.50.247:9060/get_classcomp").json()
        for modelfile in complistselected[comp]:
            communication = complistselected[comp][modelfile]['communication']
            quantity = complistselected[comp][modelfile]['Quantity']
            #print("Component node details: ",modelfile,communication,quantity)
            if not modelfile or str(modelfile).strip().upper() == "N/A":
                print(f"Skipping invalid component name for class storage: {modelfile}")
                continue

            #print("Getting all classed component: ",getclass)
            compclassdat = None
            if modelfile not in list(getclass):
                try:
                    # Step 1: duct_search_function — get real-world description of this component
                    search_refs = duct_search_function(email, project_name, modelfile)
                    search_description = ""
                    if search_refs:
                        if isinstance(search_refs, list):
                            search_description = " | ".join(str(r) for r in search_refs[:3])
                        else:
                            search_description = str(search_refs)
                    print(f"[class_resolve] duct_search description for '{modelfile}': {search_description[:120]}")

                    # Step 2: nemotron_chat — use both model name AND search description for better accuracy
                    search_context = f" Based on this real-world description: '{search_description}'." if search_description else ""
                    nemotron_command = (
                        "What is the class of the electronic component '" + modelfile + "'?"
                        + search_context
                        + " Answer ONLY with the class name from this list: "
                        + str(list(commu_mapnode))
                        + ". No explanation."
                    )
                    resp = requests.post(
                        "http://192.168.50.4:8332/nemotron_chat",
                        json={"email": email, "command": nemotron_command}
                    )
                    resp_json = resp.json()
                    aiselectclass = resp_json.get(email)
                    if not aiselectclass:
                        raise ValueError(f"Invalid nemotron_chat response: {resp_json}")
                    print(f"[class_resolve] nemotron_chat raw answer for '{modelfile}': {aiselectclass}")
                    # Record token usage — use actual usage from response if available, else estimate
                    _usage = resp_json.get("usage") or resp_json.get("token_usage") or {}
                    _prompt_tok = _usage.get("prompt_tokens") or token_tracker.estimate_tokens(nemotron_command)
                    _completion_tok = _usage.get("completion_tokens") or token_tracker.estimate_tokens(str(aiselectclass))
                    token_tracker.record(_prompt_tok, _completion_tok, model="nemotron", email=email)

                    # Step 3: semantic /processing_part_match against full commu_mapnode list
                    # This corrects any slight wording differences in the AI answer
                    sem_resp = requests.post(
                        f"{SERVICE_URLS['semantic_match']}/processing_part_match",
                        json={email: {"project_name": project_name, 'command': aiselectclass, 'ref_data': list(commu_mapnode)}}
                    )
                    sem_json = sem_resp.json()
                    compclassdat = sem_json.get('max_command')
                    if not compclassdat:
                        raise ValueError(f"Invalid semantic_match response: {sem_json}")
                    print(f"[class_resolve] semantic match resolved '{modelfile}' -> '{compclassdat}'")

                    requests.post(
                        "http://192.168.50.247:9060/store_classcomps",
                        json={"modelfile": modelfile, "class": compclassdat}
                    ).json()
                    getclass[modelfile] = compclassdat
                except Exception as e:
                    print(f"Error resolving class for {modelfile}: {e}")

            if modelfile in list(getclass):
                compclassdat = getclass[modelfile]
                # If class came from cache (no AI call was made), count as cache hit
                if modelfile in list(getclass) and compclassdat:
                    token_tracker.record_cache_hit(email=email)

            if not compclassdat:
                print(f"ERROR: Could not determine class for '{modelfile}'; skipping node.")
                continue

            if compclassdat not in mapping_node[comp]:
              print(f"ERROR: Stored class '{compclassdat}' not found in mapping_node[{comp}] for '{modelfile}'. Skipping node.")
              continue

            for qty in range(0, quantity):
                existing_ids = [int(i) for i in drawflow_payload["drawflow"]["Home"]["data"].keys()] if drawflow_payload["drawflow"]["Home"]["data"] else [0]
                node_id = max(existing_ids) + 1
                node_name = modelfile + "_" + str(node_id)
                pos_x = comp_x
                pos_y = 200 + 120 * (qty + existing_ids.count(node_id))
                #print(f"Creating node: id={node_id}, name={node_name}, class={compclassdat}, pos=({pos_x},{pos_y})")
                nodestruct_resp = node_structure(
                    node_id,
                    node_name,
                    compclassdat,
                    mapping_node[comp][compclassdat],
                    pos_x,
                    pos_y
                )
                #print("Node structure respnse: ", nodestruct_resp)
                drawflow_payload["drawflow"]["Home"]["data"][str(node_id)] = nodestruct_resp
                store_nodeid[node_id] = modelfile
      
        if comp == "Motion_system":  
          print("Adding the node component for the actuator of the motion system require in the system") #Getting the actuator and connection for for the group components of the motion system 
          groupnodecomp = requests.get("http://192.168.50.247:9060/get_group_comps").json()[email][project_name] #Getting the group of the component selected of the motion system like the actuator and propulstion system  
          print("Getting the group node: ",groupnodecomp) #Getting the group node of the component that will loop iteration for the selection 
          #Store  list of the components in the group of the propulsion system and terrain and the class system 
          #Connect the node between the group    
          for key_mani in groupnodecomp:  #Getting the key of the manipulator and propulsion system and gripper require on he certain type of the robotic    
            
            
            for ctp in groupnodecomp[key_mani]:
                
                print("Getting the group components: ",key_mani,ctp)
                
                if ctp == "Arms": #Getting the group node of the aviation propulsion system   
                     print("Getting arms mcus: ",groupnodecomp[key_mani][ctp]['MCU']) #Getting the microcontroller unit 
                     print("Getting communication protocol: ",groupnodecomp[key_mani][ctp]['Protocol_Main']) #Getting the protocol 
                     print("Servo Arms require: ",groupnodecomp[key_mani][ctp]['Count']*groupnodecomp[key_mani][ctp]['Joints'])
                     store_manipulator_id[ctp] = groupnodecomp[key_mani][ctp]['Count']*groupnodecomp[key_mani][ctp]['Joints']
                     #Ading the node of the mcus for the Arms 
                     existing_ids = [int(i) for i in drawflow_payload["drawflow"]["Home"]["data"].keys()] if drawflow_payload["drawflow"]["Home"]["data"] else [0]
                     node_id = max(existing_ids) + 1 
                     print("MCUs Arm node ID: ",node_id) #Getting the mcus node id input 
                     node_name = groupnodecomp[key_mani][ctp]['MCU']+"_"+str(node_id) #getting the node name and id mapping 
                     pos_x  = category_x["mcus_node"] #Getting the x position of the node from the category
                     pos_y = 200 + 120 * (existing_ids.count(node_id)) #Getting
                     drawflow_payload["drawflow"]["Home"]["data"][str(node_id)] = node_structure(node_id,node_name,"mcus_node",mapping_node["Microcontroller"]["mcus"],pos_x,pos_y) #Adding the node structure of the mcus for the arm into the drawflow payload
                     store_nodeid[node_id] = groupnodecomp[key_mani][ctp]['MCU'] #main_component_selected["Microcontroller"] #Storing the node id and the component of the microcontroller in the storage for the connection between the node
                     #Store the node id of the group of Arm components
                     store_mcusgoupmanipulator[node_id]  = main_component_selected["Microcontroller"] #Storing
                     #Store the connection of the mcus node to the SBC node  
                     #Checking the existing of the SBC node in the class first 
                    
                if ctp == "Gripper":
                     print("Getting gripper mcus: ",groupnodecomp[key_mani][ctp]['MCU']) #Getting the microcontroller unit for the gripper system  
                     print("Getting communication protocol: ",groupnodecomp[key_mani][ctp]['Protocol_Main'])  
                     print("Getting the finger jonts require: ",groupnodecomp[key_mani][ctp]['Fingers']*groupnodecomp[key_mani][ctp]['Joints'])
                     store_manipulator_id[ctp] = groupnodecomp[key_mani][ctp]['Fingers']*groupnodecomp[key_mani][ctp]['Joints']
                     #Ading the node of the mcus for the gripper
                     existing_ids = [int(i) for i in drawflow_payload["drawflow"]["Home"]["data"].keys()] if drawflow_payload["drawflow"]["Home"]["data"] else [0]
                     node_id = max(existing_ids) + 1 
                     print("MCUs Gripper node ID: ",node_id) #Getting the mcus node id input 
                     existing_ids = [int(i) for i in drawflow_payload["drawflow"]["Home"]["data"].keys()] if drawflow_payload["drawflow"]["Home"]["data"] else [0]
                     node_id = max(existing_ids) + 1 
                     print("MCUs Gripper node ID: ",node_id) #Getting the mcus node id input 
                     node_name = groupnodecomp[key_mani][ctp]['MCU']+"_"+str(node_id) #getting the node name and id mapping 
                     pos_x  = category_x["mcus_node"] #Getting the x position of the node from the category
                     pos_y = 200 + 120 * (existing_ids.count(node_id)) #Getting
                     drawflow_payload["drawflow"]["Home"]["data"][str(node_id)] = node_structure(node_id,node_name,"mcus_node",mapping_node["Microcontroller"]["mcus"],pos_x,pos_y) #Adding the node structure of the mcus for the arm into the drawflow payload
                     store_nodeid[node_id] = groupnodecomp[key_mani][ctp]['MCU'] #Storing the node id and the component of the microcontroller in the storage for the connection between the node
                     #Store the node id of the group of the gripper or hand type data  
                     store_mcusgoupmanipulator[node_id] = main_component_selected["Microcontroller"] #Storing the group of the mcus on the manipulator and gripper
                     #Store the connection of the mcus node to the SBC node 
                      
      # --- Begin: Calculate terrain_propulsion after manipulator loop ---
      total_arms = store_manipulator_id.get("Arms", 0)
      total_gripper = store_manipulator_id.get("Gripper", 0)
      total_required = total_arms + total_gripper
         
      # Fetch optimize_select data to count selected servo_motor
      try:
        optimize_select_url = "http://192.168.50.247:9060/get_optimize_select"
        optimize_select = requests.get(optimize_select_url).json()[email][project_name]
        servo_selected = 0
        if "Motion_system" in optimize_select:
          for modelfile, compinfo in optimize_select["Motion_system"].items():
            if compinfo.get("class", "") == "servo_motor":
              servo_selected += compinfo.get("Quantity", 0)
        # Subtract selected servos from required
        terrain_propulsion = total_required - servo_selected
        print(f"Total required (arms + gripper): {total_required}, Servo selected: {servo_selected}, Terrain propulsion: {terrain_propulsion}")
        store_manipulator_id["terrain_propulsion"] = terrain_propulsion
      except Exception as e:
        print(f"Error calculating terrain_propulsion: {e}")
      # --- End: Calculate terrain_propulsion ---
          
      #Connect the software node and configuretion at the output of the SBC node for control the robot middleware and firmware     
      if comp == "Sofware": #Getting the software node for the system   
             print("The software node is detected") #Getting the software of the node 
             print(comp,complistselected[comp]) #complistselected[comp]) #Gettng the software node update data data to generate the node 
    getclass_servo = requests.get("http://192.168.50.247:9060/get_classcomp").json() #Getting the JSON data of the components class 
    #store_local_servoclass = {}
    #class_components = {} #Store class and list of the category component require 
      
    #Checking all the current total ID of the components on each category with the number of the components in category and class to estimate the connection type and protocol require on the system 
    for comp_id in list(drawflow_payload["drawflow"]["Home"]["data"]):
      # Store the local class and category of each component in the drawflow
      comp_class = drawflow_payload["drawflow"]["Home"]["data"][comp_id]['class']
      comp_name = drawflow_payload["drawflow"]["Home"]["data"][comp_id]['name']
      print("search servo class in drawflownode: ", comp_id, comp_name, comp_class)
      if comp_class not in class_components: 
        class_components[comp_class] = []
      # Check if this comp_id is already in the list for this class
      exists = any(str(comp_id) in d for d in class_components[comp_class])
      if not exists:
        class_components[comp_class].append({str(comp_id): comp_name})

    print("Class components in the  storage node: ",class_components)  
    def get_first_node_id(class_name):
        nodes = class_components.get(class_name)
        if not nodes:
            return None
        return list(nodes[0].keys())[0]

    def get_all_node_ids(class_name):
        return [list(item.keys())[0] for item in class_components.get(class_name, [])]

    #Checking the class of the components and the quantity of the servo motor require for the terrain propulsion or manipulator 
    for ics in list(getclass_servo):
        store_local_servoclass[getclass_servo[ics]] = ics 
        if getclass_servo[ics] == "servo_motor":
               ops_select = requests.get("http://192.168.50.247:9060/get_optimize_select").json()[email][project_name]["Motion_system"][ics] #Getting optimize selection components 
               print("Selected total servo motor: ",ops_select['Quantity'] - store_manipulator_id["terrain_propulsion"]) #Getting the optimize selection data for the servo motor to calculate the terrain propulsion requirement")
                
    print("Calculate number of servo require for servo multiplexer: ",ops_select['Quantity'] - store_manipulator_id["terrain_propulsion"]) #Use the  total number of the     
    quantity  = ops_select['Quantity'] - store_manipulator_id["terrain_propulsion"]
    # Safely remove servo motors above the allowed quantity
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    
    # Extract unselected servos from the original total list before modifying
    original_servo_nodes = list(class_components['servo_motor'])
    unselected_servos = original_servo_nodes[quantity:]
    selected_servos = original_servo_nodes[:quantity]
    
    print("Original total servo motor nodes:", original_servo_nodes)
    
    #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
       #Getting the mcus database from the existing available mcus in the id node 
    print("Unselected servo: ",unselected_servos) #Getting the list of the Unselected servo first 
    #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
    # Build MCU PWM capacity from available mcus_node entries.
    mcus_pwm_capacity = []
    for mcr in class_components.get('mcus_node', []):
        candidate_id = list(mcr)[0]
        candidate_name = mcr[candidate_id]
        modelname = candidate_name.split("_")[0]
        print("Evaluating MCU for servo support:", candidate_id, candidate_name, modelname)

        try:
            mcus_response = requests.post(
                f"{SERVICE_URLS['mcu_db']}/mcus_dbpath",
                json={"email": email, "project_name": project_name, "mcusdata": modelname}
            ).json()
            mcus_pin_map = get_mcu_servo_pwm_pins(mcus_response, email, project_name)
        except Exception as exc:
            print(f"Error fetching MCU pin map for {candidate_name}: {exc}")
            mcus_pin_map = {}

        available_pins = []
        for pin_name, entries in mcus_pin_map.items():
            for entry in entries:
                available_pins.append({
                    "pin_name": pin_name,
                    "pin_number": entry.get("pin_number"),
                    "alt_function": entry.get("alt_function"),
                })

        mcus_pwm_capacity.append({
            "mcus_id": candidate_id,
            "mcus_name": candidate_name,
            "available_pins": available_pins,
        })

        print(f"MCU {candidate_name} PWM-capable pins: {len(available_pins)}")

    # Attach unselected servos to MCUs until PWM capacity is exhausted.
    for servo in unselected_servos:
        servo_node_id = list(servo)[0]
        servo_name = servo[servo_node_id]
        print("Connect unselected servo to mcus name: ", servo_node_id, servo_name)

        selected_mcu = None
        selected_pin = None
        for mcus_info in mcus_pwm_capacity:
            if mcus_info["available_pins"]:
                selected_mcu = mcus_info
                selected_pin = mcus_info["available_pins"].pop(0)
                break

        if not selected_mcu:
            print(f"Warning: no MCU has available servo PWM pins for servo node {servo_node_id}")
            continue

        target_mcus_id = selected_mcu["mcus_id"]
        if str(target_mcus_id) in drawflow_payload["drawflow"]["Home"]["data"] and str(servo_node_id) in drawflow_payload["drawflow"]["Home"]["data"]:
            mcus_input_pin = commu_mapnode["mcus_node"]["input"]["PWM"]
            servo_output_pin = commu_mapnode["servo_motor"]["output"]["Angle"]
            drawflow_payload["drawflow"]["Home"]["data"][str(target_mcus_id)]["inputs"][mcus_input_pin]["connections"].append({
                "node": str(servo_node_id),
                "input": servo_output_pin
            })
            print(
                f"Connected unselected servo {servo_node_id} ({servo_name}) to MCU {selected_mcu['mcus_name']} "
                f"using pin {selected_pin['pin_name']} ({selected_pin['alt_function']})"
            )
        else:
            print(f"Warning: MCU node or servo node missing in drawflow for {servo_node_id}")
    #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>        
    #Logic condition to connect the drawflow cconnection list 
    print("Current MCUs list in the class: ",class_components['mcus_node']) #Checking the essting node of the MCUs list 
    for mcr in class_components['mcus_node']:
           mcus_id = list(mcr)[0] #Getting the mcus id 
           mcus_name = mcr[mcus_id] #Getting the mcus name 
           #Use the semantic post request to the 
           print("Existing_mcus_node: ",mcus_id,mcus_name,mcus_name.split("_"))  
           modelname = mcus_name.split("_")[0] #Getting the model name of the mcus selected 
           #allstm= requests.get(f"{SERVICE_URLS['mcu_db']}/all_mcusdb").json()
           print("MCUs model name: ",modelname)  
           mcus_response = requests.post(
               f"{SERVICE_URLS['mcu_db']}/mcus_dbpath",
               json={"email": email, "project_name": project_name, "mcusdata": modelname}
           ).json()
           mcusautoselect = mcus_response[email][project_name]
           print("mcus_structure: ", mcusautoselect) #Getting the mcus autoselect  

           mcus_servo_pin_map = get_mcu_servo_pwm_pins(mcus_response, email, project_name)
           print("MCU servo PWM pin map: ", mcus_servo_pin_map)
           if not mcus_servo_pin_map:
               print(f"Warning: no TIM/PWM servo pins found for MCU model {modelname}")
    # Keep only the allowed quantity of selected servos
    class_components['servo_motor'] = selected_servos
    
    print("Unselected servo motors extracted:", unselected_servos)
    print("Existing (Selected) servo motor in the node:", class_components['servo_motor'])
    print("Number of existing servo motor node: ", len(class_components['servo_motor']))
    #Now calculate the number of servo multiplexer require based on the exisitng servo multiplexer id 
    print("Current servo mux list: ",class_components['Servo_multiplexer']) #Getting the current servo mux list 
    #PCA9685 servo mux channel require
    servo_mux_channel = 16 #Each PCA9685 can control up to 16 servo motors
    #Checking the channel of the servo mux channel from the AI 
    #Calculate the number of the servo multiplexer require from the servo selected based on the numbef of ID of servo selected 
    quantity_mux = math.ceil(len(class_components['servo_motor']) / servo_mux_channel) #Calculate the number of the servo multiplexer require based on the number of the servo selected and the channel of the servo multiplexer
    print("Quantity of servo mux require: ",quantity_mux) #Getting the servo mux total 
    print("current number of servo mux: ",len(class_components['Servo_multiplexer']))
    servo_mux_remainder  = quantity_mux - len(class_components['Servo_multiplexer']) #Getting the servo mux require in the remainder calculater from the existing 
    print("Remain number of the servo node: ", servo_mux_remainder)
    
    # --- Custom logic for servo multiplexer sizing and servo motor assignment ---
    servo_mux_channel = 16 # Each PCA9685 can control up to 16 servo motors
    quantity_mux = math.ceil(len(class_components['servo_motor']) / servo_mux_channel)
    current_servo_mux_count = len(class_components.get('Servo_multiplexer', []))
    servo_mux_remainder  = quantity_mux - current_servo_mux_count
    print("Remain number of the servo node: ", servo_mux_remainder)

    if servo_mux_remainder > 0:
      print("Add the remaining servo multiplexer nodes required by servo count")
      if current_servo_mux_count > 0:
          modelid = list(class_components['Servo_multiplexer'][0])[0]
          split_name = class_components['Servo_multiplexer'][0][modelid].split("_")
          split_name.pop()
          model_name_base = "_".join(split_name)
      else:
          model_name_base = "PCA9685_16Channel_PWM"
      for _ in range(servo_mux_remainder):
          existing_ids = [int(i) for i in drawflow_payload["drawflow"]["Home"]["data"].keys()] if drawflow_payload["drawflow"]["Home"]["data"] else [0]
          node_id = max(existing_ids) + 2
          node_name = model_name_base + " _" + str(node_id)
          pos_x = 200 + 350 * category_order.index("Motion_system")
          pos_y = 200 + 120 * (len(class_components['Servo_multiplexer']) + existing_ids.count(node_id))
          nodestruct_resp = node_structure(
            node_id,
            node_name,
            "Servo_multiplexer",
            mapping_node["Motion_system"]["Servo_multiplexer"],
            pos_x,
            pos_y
          )
          drawflow_payload["drawflow"]["Home"]["data"][str(node_id)] = nodestruct_resp
          store_nodeid[node_id] = model_name_base
          class_components['Servo_multiplexer'].append({node_id: node_name})
    else:
      print("Existing servo multiplexer nodes already cover all servo motors")

    servo_mux_ids = [list(item)[0] for item in class_components.get('Servo_multiplexer', [])]
    for index, servo in enumerate(class_components.get('servo_motor', [])):
          servo_id = list(servo)[0]
          if not servo_mux_ids:
              print("Warning: no servo multiplexer available to connect servo motor", servo_id)
              continue
          mux_node_id = servo_mux_ids[min(index // servo_mux_channel, len(servo_mux_ids) - 1)]
          print("Connecting servo motor", servo_id, "to servo multiplexer", mux_node_id)
          servo_mux_input_pin = commu_mapnode["Servo_multiplexer"]["input"]["PWM"]
          servo_output_pin = commu_mapnode["servo_motor"]["output"]["Angle"]
          drawflow_payload["drawflow"]["Home"]["data"][str(mux_node_id)]["inputs"][servo_mux_input_pin]['connections'].append({
              "node": str(servo_id),
              "input": servo_output_pin
          })

    # --- I2C multiplexer node generation logic ---
    channel_i2c_mux = 8
    i2c_sensor_count = (
        len(class_components.get('Servo_multiplexer', []))
        + len(class_components.get('IMU', []))
        + len(class_components.get('Encoder', []))
    )
    quantity_mux_before = i2c_sensor_count / channel_i2c_mux
    num_i2c_mux = 1 if i2c_sensor_count > 0 and quantity_mux_before <= 1 else math.ceil(quantity_mux_before)
    print(f"Connecting I2C devices (servo mux + IMU + Encoder = {i2c_sensor_count}) ===> I2C mux (x{num_i2c_mux}) ===> mcus_node == SBC_node")
    i2c_mux_ids = []
    for i in range(num_i2c_mux):
     existing_ids = [int(i) for i in drawflow_payload["drawflow"]["Home"]["data"].keys()] if drawflow_payload["drawflow"]["Home"]["data"] else [0]
     node_id = max(existing_ids) + 2 + i
     model_name = "TCA9548A.glb"
     node_name = model_name + " _" + str(node_id)
     pos_x = 200 + 350 * category_order.index("Motion_system")
     pos_y = 200 + 120
     nodestruct_resp = node_structure(
       node_id,
       node_name,
       "I2C_multiplexer",
       mapping_node["I2C_multiplexer"]["I2C_multiplexer"],
       pos_x,
       pos_y
     )
     drawflow_payload["drawflow"]["Home"]["data"][str(node_id)] = nodestruct_resp
     store_nodeid[node_id] = model_name
     i2c_mux_ids.append(node_id)
     print("Node input_I2C_mux: ",drawflow_payload["drawflow"]["Home"]["data"][str(node_id)]['inputs'])

    i2c_devices = []
    for servo_mux in class_components.get('Servo_multiplexer', []):
          i2c_devices.append((list(servo_mux)[0], 'Servo_multiplexer'))
    for imu in class_components.get('IMU', []):
          i2c_devices.append((list(imu)[0], 'IMU'))

    for index, (device_id, device_type) in enumerate(i2c_devices):
          mux_node_id = i2c_mux_ids[min(index // channel_i2c_mux, len(i2c_mux_ids) - 1)]
          print("Connecting node:", device_type, device_id, "to I2C mux node:", mux_node_id)
          drawflow_payload["drawflow"]["Home"]["data"][str(mux_node_id)]["inputs"]["input_1"]["connections"].append({
              "node": device_id,
              "input": commu_mapnode[device_type]["output"]["I2C"]
          })
    if len(class_components.get('Encoder', [])) > 0:
          print("Encoder count included in I2C mux sizing only; encoder I/O remains on digital/GPIO paths unless specifically mapped to I2C.")
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")       
                            
    # Order: SBC -> Serial -> CSI -> MCU -> Sensors -> Bus(I2C/UART/SPI/CAN) ->
    # Servo_multiplexer -> Flight_controller -> ESC -> Thruster/Propulsion -> Actuators/Motors -> Others
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    print("Connecting the node between the group of the components then connect the data of the components connection to each class and communication protocol require in the system of the connection")
    print("Checking the class of the components: ",class_components) 
    complistselected = requests.get("http://192.168.50.247:9060/get_optimize_select").json()[email][project_name]  #Getting the list components selected by the email and project_name
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    category_class_map = {
    "Single_Board_computer": [
        "SBC_node"
    ],
    "Microcontroller": [
        "mcus_node"
    ],
    "Motion_system": [
        "Servo_multiplexer", "I2C_multiplexer", "DC_motor_driver", "Stepper_motor_driver",
        "BLDC_motor_driver", "Flight_controller", "ESC_electronics_speed_controller",
        "servo_motor", "stepper_motor", "dc_motor", "bldc_motor", "Duct_fan_thruster", "Micro_jet_engine"
    ],
    "Sensors": [
        "IMU", "Distance_sensor", "Force_sensor", "Proximity_sensor", "Encoder", "Ultrasonic_sensor", "LIDAR"
    ],
    "Vision_system": [
        "USB_camera", "CSI_camera"
    ],
    "Navigation_system": [
        "navigation_input", "GPS"
    ],
    "Audio_system": [
        "Audio_amplifier", "USB_sound_card", "Microphone", "Speaker"
    ],
    "Communication_system": [
        "Cellular_LTE"
    ],
    }
    if "Single_Board_computer" in list(main_component_selected) and "Microcontroller" in list(main_component_selected):
              print("Connecting the component to the microcontroller in case of the SBC and mcus detected ")
              sbc_id = get_first_node_id("SBC_node")
              mcus_id = get_first_node_id("mcus_node")
              if sbc_id is None:
                    print("Warning: SBC_node not found when connecting SBC and MCU components")
              if mcus_id is None:
                    print("Warning: mcus_node not found when connecting SBC and MCU components")
              #All mcus node connect to the SBC in this case detected all the SBC and mcus node at one 
              if sbc_id:
                        for mcusmod in class_components.get("mcus_node", []): 
                          mcus_id = list(mcusmod)[0]
                          print("Connect mcus to the sbc nodd:",mcus_id)
                          serial_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][serial_input_pin]['connections'].append({"node": str(mcus_id), "input": commu_mapnode["mcus_node"]["output"]["Serial"]})
              #Connect the camera to the SBC node 
              if sbc_id and "USB_camera" in class_components:
                        for cammod in class_components["USB_camera"]: 
                          cam_id = list(cammod)[0]
                          print("Connect camera to the sbc nodd:",cam_id)
                          camera_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][camera_input_pin]['connections'].append({"node": str(cam_id), "input": commu_mapnode["USB_camera"]["output"]["Serial"]})
              if sbc_id and "CSI_camera" in class_components:
                        for cammod in class_components["CSI_camera"]: 
                          cam_id = list(cammod)[0]
                          print("Connect camera to the sbc nodd:",cam_id)
                          camera_input_pin = commu_mapnode["SBC_node"]["input"]["CSI"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][camera_input_pin]['connections'].append({"node": str(cam_id), "input": commu_mapnode["CSI_camera"]["output"]["CSI"]})
              #Connect the Flight controller to the MCUs    
              if mcus_id and "Flight_controller" in class_components:
                     for fcmod in class_components["Flight_controller"]: 
                          fc_id = list(fcmod)[0]
                          print("Connect flight controller to the mcus nodd:",fc_id)
                          fc_input_pin = commu_mapnode["mcus_node"]["input"]["UART"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][fc_input_pin]['connections'].append({"node": str(fc_id), "input": commu_mapnode["Flight_controller"]["output"]["UART"]})   
              #communication system for the Cellular LTE connection to the SBC node 
              if sbc_id and "Cellular_LTE" in class_components:
                    for cellmod in class_components["Cellular_LTE"]: 
                          cell_id = list(cellmod)[0]
                          print("Connect cellular LTE to the sbc nodd:",cell_id)
                          cell_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][cell_input_pin]['connections'].append({"node": str(cell_id), "input": commu_mapnode["Cellular_LTE"]["output"]["Serial"]})     
              #Lidar sensors class connection to the sbc node 
              if sbc_id and "LIDAR" in class_components:
                    for lidarmod in class_components["LIDAR"]: 
                          lidar_id = list(lidarmod)[0]
                          print("Connect LIDAR to the sbc nodd:",lidar_id)
                          lidar_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][lidar_input_pin]['connections'].append({"node": str(lidar_id), "input": commu_mapnode["LIDAR"]["output"]["Serial"]})
              #Radar sensors class connection to the SBC node 
              if mcus_id and "Distance_sensor" in class_components:
                    for radarmod in class_components["Distance_sensor"]: 
                          radar_id = list(radarmod)[0]
                          print("Connect Radar to the mcus node:",radar_id)
                          radar_input_pin = commu_mapnode["mcus_node"]["input"]["Analog"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][radar_input_pin]['connections'].append({"node": str(radar_id), "input": commu_mapnode["Distance_sensor"]["output"]["Analog"]})
              if mcus_id and "Ultrasonic_sensor" in class_components:
                    for ultramod in class_components["Ultrasonic_sensor"]: 
                          ultra_id = list(ultramod)[0]
                          print("Connect Ultrasonic sensor to the mcus node:",ultra_id)
                          ultra_input_pin = commu_mapnode["mcus_node"]["input"]["Digital"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][ultra_input_pin]['connections'].append({"node": str(ultra_id), "input": commu_mapnode["Ultrasonic_sensor"]["output"]["Digital"]})
              if mcus_id and "Force_sensor" in class_components:
                    for forcemod in class_components["Force_sensor"]: 
                          force_id = list(forcemod)[0]
                          print("Connect Force sensor to the mcus node:",force_id)
                          force_input_pin = commu_mapnode["mcus_node"]["input"]["Analog"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][force_input_pin]['connections'].append({"node": str(force_id), "input": commu_mapnode["Force_sensor"]["output"]["Analog"]})
              if "ESC_electronics_speed_controller" in class_components:
                     for escmod in class_components["ESC_electronics_speed_controller"]: 
                          esc_id = list(escmod)[0]
                          print("Connect ESC to the flight controller or MCU node:", esc_id)
                          if "Flight_controller" in class_components:
                              print("Flight controller is detected in the system for the connection between the ESC and flight controller node")
                              flight_input_pin = commu_mapnode["Flight_controller"]["input"]["PWM"]
                              for fli in class_components["Flight_controller"]:
                                 flight_id = list(fli)[0]
                                 drawflow_payload["drawflow"]["Home"]["data"][str(flight_id)]["inputs"][flight_input_pin]['connections'].append({"node": str(esc_id), "input": commu_mapnode["ESC_electronics_speed_controller"]["output"]["PWM"]})
                          elif mcus_id:
                              print("No flight controller detected, connecting ESC to MCU PWM input")
                              mcus_input_pin = commu_mapnode["mcus_node"]["input"]["PWM"]
                              drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][mcus_input_pin]['connections'].append({"node": str(esc_id), "input": commu_mapnode["ESC_electronics_speed_controller"]["output"]["PWM"]})
                          else:
                              print("ESC has no Flight_controller or MCU to connect to")
              if "Duct_fan_thruster" in class_components:
                      for ductmod in range(0,len(class_components["Duct_fan_thruster"])): 
                            duct_id = list(class_components["Duct_fan_thruster"][ductmod])[0]
                            esc_id = list(class_components["ESC_electronics_speed_controller"][ductmod])[0] 
                            print("Connect Duct fan thruster to the mcus node:",duct_id,class_components["Duct_fan_thruster"][ductmod],esc_id,class_components["ESC_electronics_speed_controller"][ductmod])
                            drawflow_payload["drawflow"]["Home"]["data"][str(esc_id)]["inputs"][commu_mapnode["ESC_electronics_speed_controller"]["input"]["PWM"]]['connections'].append({"node": str(duct_id), "input": commu_mapnode["Duct_fan_thruster"]["output"]["PWM"]})  
                                 
              #Dectect the I2C mux node to connect to the main system of the mcus in case detect both the SBC and mcus node connection 
              for ser in list(store_nodeid): 
                  val_store = store_nodeid[ser]  #Getting the node store of the val    
                  #<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<,
                  #Logic connection for the I2C mux 
                  if "TCA9548A.glb"  ==  val_store:
                     print("I2C mux node is detected in the system for the connection between the SBC and microcontroller node")
                     #Getting I2C MlbUX connect to the mcus nod 
                     print("Node_ID and model name: ",ser,val_store)
                     sbc_id = get_first_node_id("SBC_node")
                     mcus_id = get_first_node_id("mcus_node")
                     if sbc_id and mcus_id:
                          serial_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][serial_input_pin]['connections'].append({"node": str(mcus_id), "input": commu_mapnode["mcus_node"]["output"]["Serial"]})
                          i2c_input_pin = commu_mapnode["mcus_node"]["input"]["I2C"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][i2c_input_pin]['connections'].append({"node": ser, "input": "output_1"})
                     else:
                          print("Unable to connect I2C mux: missing SBC_node or mcus_node")
                  #Checking the class of the components by the value of the node model name to connect by the cateoy of the components based on the optimized select 
                  #print("Checking components class matching of ",val_store)
                  
    if "Single_Board_computer" in list(main_component_selected) and "Microcontroller" not in list(main_component_selected):
              print("Connecting the compont to only singleboard computer")
              sbc_id = get_first_node_id("SBC_node")
              if sbc_id is None:
                    print("Warning: SBC_node not found for SBC-only connection logic")
              if sbc_id and "USB_camera" in class_components:
                        for cammod in class_components["USB_camera"]: 
                          cam_id = list(cammod)[0]
                          print("Connect USB camera to the SBC node:", cam_id)
                          camera_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][camera_input_pin]['connections'].append({"node": str(cam_id), "input": commu_mapnode["USB_camera"]["output"]["Serial"]})
              if sbc_id and "CSI_camera" in class_components:
                        for cammod in class_components["CSI_camera"]: 
                          cam_id = list(cammod)[0]
                          print("Connect CSI camera to the SBC node:", cam_id)
                          camera_input_pin = commu_mapnode["SBC_node"]["input"]["CSI"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][camera_input_pin]['connections'].append({"node": str(cam_id), "input": commu_mapnode["CSI_camera"]["output"]["CSI"]})
              if sbc_id and "Cellular_LTE" in class_components:
                    for cellmod in class_components["Cellular_LTE"]: 
                          cell_id = list(cellmod)[0]
                          print("Connect Cellular LTE to the SBC node:", cell_id)
                          cell_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][cell_input_pin]['connections'].append({"node": str(cell_id), "input": commu_mapnode["Cellular_LTE"]["output"]["Serial"]})
              if sbc_id and "LIDAR" in class_components:
                    for lidarmod in class_components["LIDAR"]: 
                          lidar_id = list(lidarmod)[0]
                          print("Connect LIDAR to the SBC node:", lidar_id)
                          lidar_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][lidar_input_pin]['connections'].append({"node": str(lidar_id), "input": commu_mapnode["LIDAR"]["output"]["Serial"]})
              if sbc_id and "GPS" in class_components:
                    for gpsmod in class_components["GPS"]: 
                          gps_id = list(gpsmod)[0]
                          print("Connect GPS to the SBC node:", gps_id)
                          gps_input_pin = commu_mapnode["SBC_node"]["input"]["UART"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][gps_input_pin]['connections'].append({"node": str(gps_id), "input": commu_mapnode["GPS"]["output"]["UART"]})
              if sbc_id and "navigation_input" in class_components:
                    for navmod in class_components["navigation_input"]: 
                          nav_id = list(navmod)[0]
                          print("Connect navigation input to the SBC node:", nav_id)
                          nav_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][nav_input_pin]['connections'].append({"node": str(nav_id), "input": commu_mapnode["navigation_input"]["output"]["navigation_status"]})
              if sbc_id and "IMU" in class_components:
                    for imumod in class_components["IMU"]: 
                          imu_id = list(imumod)[0]
                          print("Connect IMU to the SBC node:", imu_id)
                          imu_input_pin = commu_mapnode["SBC_node"]["input"]["I2C"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][imu_input_pin]['connections'].append({"node": str(imu_id), "input": commu_mapnode["IMU"]["output"]["I2C"]})
              if sbc_id and "Encoder" in class_components:
                    for encmod in class_components["Encoder"]: 
                          enc_id = list(encmod)[0]
                          print("Connect Encoder to the SBC node:", enc_id)
                          enc_input_pin = commu_mapnode["SBC_node"]["input"]["GPIO"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][enc_input_pin]['connections'].append({"node": str(enc_id), "input": commu_mapnode["Encoder"]["output"]["Digital"]})
              if sbc_id and "Ultrasonic_sensor" in class_components:
                    for ultramod in class_components["Ultrasonic_sensor"]: 
                          ultra_id = list(ultramod)[0]
                          print("Connect Ultrasonic sensor to the SBC node:", ultra_id)
                          ultra_input_pin = commu_mapnode["SBC_node"]["input"]["GPIO"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][ultra_input_pin]['connections'].append({"node": str(ultra_id), "input": commu_mapnode["Ultrasonic_sensor"]["output"]["Digital"]})
              if sbc_id and "Proximity_sensor" in class_components:
                    for proxmod in class_components["Proximity_sensor"]: 
                          prox_id = list(proxmod)[0]
                          print("Connect Proximity sensor to the SBC node:", prox_id)
                          prox_input_pin = commu_mapnode["SBC_node"]["input"]["GPIO"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][prox_input_pin]['connections'].append({"node": str(prox_id), "input": commu_mapnode["Proximity_sensor"]["output"]["Digital"]})
              if "Distance_sensor" in class_components or "Force_sensor" in class_components:
                    print("Analog-only sensors cannot be connected directly to SBC_node in this mode. Use a microcontroller or ADC bridge.")
               #Dectect the I2C mux node to connect to the main system of the mcus in case detect both the SBC and mcus node connection 
              for ser in list(store_nodeid): 
                  val_store = store_nodeid[ser]  #Getting the node store of the val    
                  #<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<,
                  #Logic connection for the I2C mux 
                  if "TCA9548A.glb"  ==  val_store:
                     print("I2C mux node is detected in the system for the connection between the SBC and microcontroller node")
                     #Getting I2C MlbUX connect to the mcus nod 
                     print("Node_ID and model name: ",ser,val_store)
                     sbc_id = get_first_node_id("SBC_node")
                     mcus_id = get_first_node_id("mcus_node")
                     if sbc_id and mcus_id:
                          serial_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][serial_input_pin]['connections'].append({"node": str(mcus_id), "input": commu_mapnode["mcus_node"]["output"]["Serial"]})
                          i2c_input_pin = commu_mapnode["mcus_node"]["input"]["I2C"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][i2c_input_pin]['connections'].append({"node": ser, "input": "output_1"})
                     else:
                          print("Unable to connect I2C mux: missing SBC_node or mcus_node")
                  #Checking the class of the components by the value of the node model name to connect by the cateoy of the components based on the optimized select 
                  print("Checking components class matching of ",val_store)
    
    if "Single_Board_computer" not in list(main_component_selected) and "Microcontroller" in list(main_component_selected):
              print("Connecting the component to only microcontroller")
              if "mcus_node" in class_components:
                    for mcusmod in class_components["mcus_node"]:
                          mcus_id = list(mcusmod)[0]
                          print("Connect MCU-only components to MCU node:", mcus_id)
                          if "GPS" in class_components:
                                for gpsmod in class_components["GPS"]:
                                      gps_id = list(gpsmod)[0]
                                      print("Connect GPS to MCU node:", gps_id)
                                      gps_input_pin = commu_mapnode["mcus_node"]["input"]["UART"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][gps_input_pin]['connections'].append({"node": str(gps_id), "input": commu_mapnode["GPS"]["output"]["UART"]})
                          if "IMU" in class_components:
                                for imumod in class_components["IMU"]:
                                      imu_id = list(imumod)[0]
                                      print("Connect IMU to MCU node:", imu_id)
                                      imu_input_pin = commu_mapnode["mcus_node"]["input"]["I2C"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][imu_input_pin]['connections'].append({"node": str(imu_id), "input": commu_mapnode["IMU"]["output"]["I2C"]})
                          if "Distance_sensor" in class_components:
                                for radarmod in class_components["Distance_sensor"]:
                                      radar_id = list(radarmod)[0]
                                      print("Connect Distance sensor to MCU node:", radar_id)
                                      radar_input_pin = commu_mapnode["mcus_node"]["input"]["Analog"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][radar_input_pin]['connections'].append({"node": str(radar_id), "input": commu_mapnode["Distance_sensor"]["output"]["Analog"]})
                          if "Force_sensor" in class_components:
                                for forcemod in class_components["Force_sensor"]:
                                      force_id = list(forcemod)[0]
                                      print("Connect Force sensor to MCU node:", force_id)
                                      force_input_pin = commu_mapnode["mcus_node"]["input"]["Analog"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][force_input_pin]['connections'].append({"node": str(force_id), "input": commu_mapnode["Force_sensor"]["output"]["Analog"]})
                          if "Proximity_sensor" in class_components:
                                for proxmod in class_components["Proximity_sensor"]:
                                      prox_id = list(proxmod)[0]
                                      print("Connect Proximity sensor to MCU node:", prox_id)
                                      prox_input_pin = commu_mapnode["mcus_node"]["input"]["Digital"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][prox_input_pin]['connections'].append({"node": str(prox_id), "input": commu_mapnode["Proximity_sensor"]["output"]["Digital"]})
                          if "Ultrasonic_sensor" in class_components:
                                for ultramod in class_components["Ultrasonic_sensor"]:
                                      ultra_id = list(ultramod)[0]
                                      print("Connect Ultrasonic sensor to MCU node:", ultra_id)
                                      ultra_input_pin = commu_mapnode["mcus_node"]["input"]["Digital"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][ultra_input_pin]['connections'].append({"node": str(ultra_id), "input": commu_mapnode["Ultrasonic_sensor"]["output"]["Digital"]})
                          if "Encoder" in class_components:
                                for encmod in class_components["Encoder"]:
                                      enc_id = list(encmod)[0]
                                      print("Connect Encoder to MCU node:", enc_id)
                                      enc_input_pin = commu_mapnode["mcus_node"]["input"]["Digital"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][enc_input_pin]['connections'].append({"node": str(enc_id), "input": commu_mapnode["Encoder"]["output"]["Digital"]})
                          if "Cellular_LTE" in class_components:
                                for cellmod in class_components["Cellular_LTE"]:
                                      cell_id = list(cellmod)[0]
                                      print("Connect Cellular LTE to MCU node:", cell_id)
                                      cell_input_pin = commu_mapnode["mcus_node"]["input"]["UART"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][cell_input_pin]['connections'].append({"node": str(cell_id), "input": commu_mapnode["Cellular_LTE"]["output"]["Serial"]})
                          if "LIDAR" in class_components:
                                for lidarmod in class_components["LIDAR"]:
                                      lidar_id = list(lidarmod)[0]
                                      print("Connect LIDAR to MCU node:", lidar_id)
                                      lidar_input_pin = commu_mapnode["mcus_node"]["input"]["UART"]
                                      drawflow_payload["drawflow"]["Home"]["data"][str(mcus_id)]["inputs"][lidar_input_pin]['connections'].append({"node": str(lidar_id), "input": commu_mapnode["LIDAR"]["output"]["Serial"]})
                          if "USB_camera" in class_components or "CSI_camera" in class_components:
                                print("USB/CSI cameras cannot be connected directly to MCU-only mode; SBC_node is required.")
                     #Dectect the I2C mux node to connect to the main system of the mcus in case detect both the SBC and mcus node connection 
              for ser in list(store_nodeid): 
                  val_store = store_nodeid[ser]  #Getting the node store of the val    
                  #<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<,
                  #Logic connection for the I2C mux 
                  if "TCA9548A.glb"  ==  val_store:
                     print("I2C mux node is detected in the system for the connection between the SBC and microcontroller node")
                     #Getting I2C MlbUX connect to the mcus nod 
                     print("Node_ID and model name: ",ser,val_store)
                     sbc_id = get_first_node_id("SBC_node")
                     mcus_id = get_first_node_id("mcus_node")
                     if sbc_id and mcus_id:
                          serial_input_pin = commu_mapnode["SBC_node"]["input"]["Serial"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][serial_input_pin]['connections'].append({"node": str(mcus_id), "input": commu_mapnode["mcus_node"]["output"]["Serial"]})
                          i2c_input_pin = commu_mapnode["SBC_node"]["input"]["I2C"]
                          drawflow_payload["drawflow"]["Home"]["data"][str(sbc_id)]["inputs"][i2c_input_pin]['connections'].append({"node": ser, "input": ""})
                     else:
                          print("Unable to connect I2C mux: missing SBC_node or mcus_node")
                  #Checking the class of the components by the value of the node model name to connect by the cateoy of the components based on the optimized select 
                  print("Checking components class matching of ",val_store)
              else:
                    print("No MCU node found to connect components")
              
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    try:
         print("Store_id_compnode",store_nodeid)
         drawflow_payload["drawflow"]["Home"]["data"]

         '''
         payloadtest = {'drawflow': {'Home': {'data': {'1': {'id': 1, 'name': 'Raspberry Pi 4 SBC', 'data': {}, 'class': 'SBC_node_1', 'html': '\n        <div>\n  <div class="title-box">Raspberry Pi 4 SBC</div>\n\n  <div class="box" style="font-size:13px;">\n\n    <div style="position:relative; width:260px; height:250px; font-size:12px;">\n\n      <!-- CHIP BODY -->\n      <div style="\n          position:absolute;\n          top:45px;\n          left:70px;\n          width:120px;\n          height:160px;\n          background:#34495e;\n          color:white;\n          display:flex;\n          align-items:center;\n          justify-content:center;\n          text-align:center;\n          border-radius:8px;\n          box-shadow:0 0 10px rgba(0,0,0,0.4);\n      ">\n        Raspberry Pi 4 SBC\n      </div>\n\n      <!-- LEFT SIDE (INPUTS / DATA SOURCES) -->\n      <div style="position:absolute; left:0; top:55px; width:70px; text-align:right;">\n        <div style="height:28px; padding-right:10px;">Serial</div>\n        <div style="height:28px; padding-right:10px;">Camera</div>\n        <div style="height:28px; padding-right:10px;">UART</div>\n        <div style="height:28px; padding-right:10px;">GPIO</div>\n        <div style="height:28px; padding-right:10px;">I2C</div>\n        <div style="height:28px; padding-right:10px;">SPI</div>\n      </div>\n\n      <!-- RIGHT SIDE (SERVICES / OUTPUTS) -->\n      <div style="position:absolute; right:0; top:55px; width:70px; text-align:left;">\n        <div style="height:28px; padding-left:10px;">Logic</div>\n        <div style="height:28px; padding-left:10px;">HTTP Node</div>\n      </div>\n\n    </div>\n\n  </div>\n</div>\n       \n    ', 'typenode': False,
         "inputs":{"input_1":{"connections":[]}}
         ,'outputs':{
          "output_1":{"connections": []}
         }, 'pos_x': 300, 'pos_y': 200}}}}}

         print("Payload test structure: ",payloadtest) 
         '''
         #Current llms to use in the system for the fast processing and accurate llms for the class component and component connection rule driven node 
         #reqdat = requests.post("http://192.168.50.4:8332/nemotron_chat",json={"email":"kornbot380@hotmail.com","command":"What is the class of the components of Raspberry pi4 answer only the class of the component  from the list provided her "+str(list_comp)+" no explaination"}).json()

         #checking the system communication protocol to classify the requirement 
         drawflow_send = {"email":email,"project_name":project_name,"payload":drawflow_payload}
         postdrawflow = requests.post(f"{SERVICE_URLS['node_store']}/store_node_generator",json=drawflow_send).json() 
         #print("Drawflow post generated node: ",postdrawflow) 
    except:
        print("Error post drawflow data")   
    return drawflow_payload            
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>         
def processing_algorithm_code_requirement(email,project_name,datajson,category_elem):
           print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
           print("Processing code and algorithm generated for the requirement") 
           print(datajson)
           #contextual_requirement= requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':sr,'ref_data':list(category_elem)}}).json()
           #print(contextual_requirement['max_command'])
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
mapping_node ={
  "Vision_system": {
    "USB_camera": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">
      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#34495e; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        USB Camera
      </div>
      <div style="position:absolute; left:0; top:75px; width:100px; text-align:right;">
        <div style="height:28px; padding-right:10px;">camera detection</div>
      </div>
      <div style="position:absolute; right:0; top:75px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">serial</div>
      </div>
    </div>
  </div>
</div>
""",
    "CSI_camera": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">
      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#34495e; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        CSI Camera
      </div>
      <div style="position:absolute; left:0; top:75px; width:100px; text-align:right;">
        <div style="height:28px; padding-right:10px;">camera detection</div>
      </div>
      <div style="position:absolute; right:0; top:75px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">serial</div>
      </div>
    </div>
  </div>
</div>
""",

    "vision_input": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"vision_input_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"vision_input_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"vision_input_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"vision_input_4\"><select id=\"vision_input_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: vision_input_status</p></div></div>",

    "image_processing": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"image_processing_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"image_processing_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"image_processing_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"image_processing_4\"><select id=\"image_processing_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: image_processing_status</p></div></div>",

    "object_detection": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"object_detection_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"object_detection_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"object_detection_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"object_detection_4\"><select id=\"object_detection_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: object_detection_status,x,y</p></div></div>",

    "face_recognition": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"face_recognition_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"face_recognition_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"face_recognition_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"face_recognition_4\"><select id=\"face_recognition_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: face_recognition_status</p></div></div>",

    "pose_detection": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"pose_detection_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"pose_detection_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"pose_detection_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"pose_detection_4\"><select id=\"pose_detection_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: pose_detection_status</p></div></div>",

    "gesture_control": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"gesture_control_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"gesture_control_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"gesture_control_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"gesture_control_4\"><select id=\"gesture_control_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: gesture_control_status</p></div></div>",

    "ocr_text_detection": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"ocr_text_detection_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"ocr_text_detection_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"ocr_text_detection_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"ocr_text_detection_4\"><select id=\"ocr_text_detection_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: ocr_text_detection_status</p></div></div>",

    "qr_code_detection": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"qr_code_detection_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"qr_code_detection_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"qr_code_detection_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"qr_code_detection_4\"><select id=\"qr_code_detection_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: qr_code_detection_status</p></div></div>",

    "aruco_marker_detection": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"aruco_marker_detection_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"aruco_marker_detection_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"aruco_marker_detection_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"aruco_marker_detection_4\"><select id=\"aruco_marker_detection_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: aruco_marker_detection_status</p></div></div>",

    "visual_odometry_navigation": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"visual_odometry_navigation_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"visual_odometry_navigation_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"visual_odometry_navigation_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"visual_odometry_navigation_4\"><select id=\"visual_odometry_navigation_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: vio_status,x,y</p></div></div>",

    "object_tracking": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"object_tracking_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"object_tracking_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"object_tracking_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"object_tracking_4\"><select id=\"object_tracking_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: object_tracking_status</p></div></div>",

    "depth_3d_perception": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"depth_3d_perception_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"depth_3d_perception_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"depth_3d_perception_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"depth_3d_perception_4\"><select id=\"depth_3d_perception_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: depth_status</p></div></div>",

    "object_3d_orientation_detection": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"object_3d_orientation_detection_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"object_3d_orientation_detection_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"object_3d_orientation_detection_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"object_3d_orientation_detection_4\"><select id=\"object_3d_orientation_detection_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: orientation_status</p></div></div>",

    "marker_localization": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"marker_localization_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"marker_localization_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"marker_localization_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"marker_localization_4\"><select id=\"marker_localization_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: marker_localization_status</p></div></div>",

    "ai_inference": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"ai_inference_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"ai_inference_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"ai_inference_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"ai_inference_4\"><select id=\"ai_inference_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: ai_inference_status</p></div></div>",

    "sensor_fusion": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"sensor_fusion_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"sensor_fusion_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"sensor_fusion_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"sensor_fusion_4\"><select id=\"sensor_fusion_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: sensor_fusion_status</p></div></div>",
    
    "self_driving_vision": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"self_driving_vision_1\"><p>Camera_number</p><input class=\"center\" type=\"text\" id=\"self_driving_vision_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"self_driving_vision_3\"><p>Port_message</p><input class=\"center\" type=\"text\" id=\"self_driving_vision_4\"><select id=\"self_driving_vision_display\"><option value=\"channel_C1\">Non</option><option value=\"channel_1\">display</option></select><p>subscribe: Raw_frame</p><p>publish: lane_status,object_detection_status,traffic_light_status,steering_angle</p></div></div>"
  },
  "Motion_system":{
   "motion_control_visualizer":"""
  <div>
    <div class="title-box">Preview (drag here)</div>
    <div class="box" style="padding:0;">
      <iframe 
        src="https://roboreactor.com/motion_control/{{profile_data}}"
        width="800"
        height="800"
        style="border:1px solid #ccc;">
      </iframe>
    </div>
  </div>

        """,
   "Servo_multiplexer":"""
<div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">

    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <!-- CHIP BODY -->
      <div style="
          position:absolute;
          top:45px;
          left:70px;
          width:120px;
          height:160px;
          background:#34495e;
          color:white;
          display:flex;
          align-items:center;
          justify-content:center;
          text-align:center;
          border-radius:8px;
          box-shadow:0 0 10px rgba(0,0,0,0.4);
          font-weight:bold;
      ">
        {{name}}
      </div>

      <!-- LEFT SIDE (INPUTS) -->
      <div style="position:absolute; left:0; top:55px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">PWM</div>
      </div>

      <!-- RIGHT SIDE (OUTPUTS / CONTROL) -->
      <div style="position:absolute; right:0; top:55px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">I2C</div>
        <div style="height:28px; padding-left:10px;">OE</div>
      </div>

    </div>

  </div>
</div>
   
   """,
   "DC_motor_driver":"""
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:180px; font-size:12px;">
      <div style="position:absolute; top:30px; left:70px; width:120px; height:120px; background:#c0392b; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        {{name}}
      </div>
      <div style="position:absolute; left:0; top:20px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">VCC</div>
        <div style="height:25px; padding-right:10px;">GND</div>
      </div>
      <div style="position:absolute; right:0; top:35px; width:70px; text-align:left;">
        <div style="height:22px; padding-left:10px;">PWM</div>
        <div style="height:22px; padding-left:10px;">Digital</div>
        <div style="height:22px; padding-left:10px;">Motor A</div>
        <div style="height:22px; padding-left:10px;">Motor B</div>
      </div>
    </div>
  </div>
</div>
   """,
"dc_motor":"""
<div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <div style="
          position:absolute; top:45px; left:70px;
          width:120px; height:160px;
          background:#34495e; color:white;
          display:flex; align-items:center; justify-content:center;
          text-align:center; border-radius:8px;
          box-shadow:0 0 10px rgba(0,0,0,0.4);
      ">
        DC Motor
      </div>

      <!-- INPUT -->
      <div style="position:absolute; left:0; top:65px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">PWM</div>
        <div style="height:28px; padding-right:10px;">DIR</div>
      </div>

      <!-- OUTPUT -->
      <div style="position:absolute; right:0; top:85px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">Torque</div>
      </div>

    </div>
  </div>
</div>

""",
   "BLDC_motor_driver":"""
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:140px; font-size:12px;">
      <div style="position:absolute; top:20px; left:70px; width:120px; height:100px; background:#2980b9; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        {{name}}
      </div>
      <div style="position:absolute; left:0; top:30px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">VCC</div>
        <div style="height:25px; padding-right:10px;">GND</div>
      </div>
      <div style="position:absolute; right:0; top:30px; width:70px; text-align:left;">
        <div style="height:20px; padding-left:10px;">PWM</div>
        <div style="height:20px; padding-left:10px;">Phase A</div>
        <div style="height:20px; padding-left:10px;">Phase B</div>
        <div style="height:20px; padding-left:10px;">Phase C</div>
      </div>
    </div>
  </div>
</div>
   """,
"bldc_motor":""""
   <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#34495e; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        BLDC
      </div>

      <div style="position:absolute; left:0; top:65px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">PWM</div>
        <div style="height:28px; padding-right:10px;">ESC</div>
      </div>

      <div style="position:absolute; right:0; top:85px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">RPM</div>
      </div>

    </div>
  </div>
</div>

""",
   "Stepper_motor_driver":"""
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:180px; font-size:12px;">
      <div style="position:absolute; top:30px; left:70px; width:120px; height:120px; background:#27ae60; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        {{name}}
      </div>
      <div style="position:absolute; left:0; top:20px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">VCC</div>
        <div style="height:25px; padding-right:10px;">GND</div>
      </div>
      <div style="position:absolute; right:0; top:30px; width:70px; text-align:left;">
        <div style="height:20px; padding-left:10px;">Digital</div>
        <div style="height:20px; padding-left:10px;">Digital</div>
        <div style="height:20px; padding-left:10px;">Digital</div>
        <div style="height:20px; padding-left:10px;">A1</div>
        <div style="height:20px; padding-left:10px;">A2</div>
        <div style="height:20px; padding-left:10px;">B1</div>
        <div style="height:20px; padding-left:10px;">B2</div>
      </div>
    </div>
  </div>
</div>
   """ ,
   "stepper_motor":"""
   <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#34495e; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Stepper
      </div>

      <div style="position:absolute; left:0; top:65px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">STEP</div>
        <div style="height:28px; padding-right:10px;">DIR</div>
        <div style="height:28px; padding-right:10px;">EN</div>
      </div>

      <div style="position:absolute; right:0; top:85px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">Position</div>
      </div>

    </div>
  </div>
</div>

  """,
 "servo_motor":"""
  <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#34495e; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Servo
      </div>

      <div style="position:absolute; left:0; top:75px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">PWM</div>
      </div>

      <div style="position:absolute; right:0; top:75px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">Angle</div>
      </div>

    </div>
  </div>
</div>
  """,
  "Duct_fan_thruster":"""
           <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#34495e; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Duct Fan
      </div>

      <div style="position:absolute; left:0; top:75px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">Thrust</div>
      </div>

      <div style="position:absolute; right:0; top:75px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">PWM</div>
      </div>

    </div>
  </div>
</div>
  """,
  "Micro_jet_engine":"""
    <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#34495e; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Jet Engine
      </div>

      <div style="position:absolute; left:0; top:65px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">Fuel</div>
        <div style="height:28px; padding-right:10px;">Ignition</div>
        <div style="height:28px; padding-right:10px;">PWM</div>
      </div>

      <div style="position:absolute; right:0; top:85px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">Thrust</div>
      </div>

    </div>
    </div>
  </div>
  """,
  "Flight_controller":"""
     <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <!-- CHIP BODY -->
      <div style="
          position:absolute;
          top:45px;
          left:70px;
          width:120px;
          height:160px;
          background:#34495e;
          color:white;
          display:flex;
          align-items:center;
          justify-content:center;
          text-align:center;
          border-radius:8px;
          box-shadow:0 0 10px rgba(0,0,0,0.4);
      ">
        Flight Ctrl
      </div>

      <!-- INPUTS (Sensors / Commands) -->
      <div style="position:absolute; left:0; top:55px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">PWM</div>
        <div style="height:28px; padding-right:10px;">Telemetry</div>
     
      </div>

      <!-- OUTPUTS (Motor Control Signals) -->
      <div style="position:absolute; right:0; top:55px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">IMU</div>
        <div style="height:28px; padding-left:10px;">GPS</div>
        <div style="height:28px; padding-left:10px;">UART</div>
        <div style="height:28px; padding-left:10px;">RC</div>


      </div>

    </div>
  </div>
</div>
  """,
  "ESC_electronics_speed_controller":"""
     <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <!-- CHIP BODY -->
      <div style="
          position:absolute;
          top:45px;
          left:70px;
          width:120px;
          height:160px;
          background:#34495e;
          color:white;
          display:flex;
          align-items:center;
          justify-content:center;
          text-align:center;
          border-radius:8px;
          box-shadow:0 0 10px rgba(0,0,0,0.4);
      ">
        ESC
      </div>

      <!-- INPUTS -->
      <div style="position:absolute; left:0; top:65px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">Phase</div>
        <div style="height:28px; padding-right:10px;">RPM</div>
      </div>

      <!-- OUTPUTS -->
      <div style="position:absolute; right:0; top:65px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">3-pwm</div>
        <div style="height:28px; padding-left:10px;">VBAT</div>
      </div>

    </div>
  </div>
</div>
  """
  },
  "Navigation_system":{
    "LIDAR": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">
      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#2c3e50; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        LIDAR Sensor
      </div>
      <div style="position:absolute; left:0; top:75px; width:100px; text-align:right;">
        <div style="height:28px; padding-right:10px;">scan_cmd</div>
      </div>
      <div style="position:absolute; right:0; top:75px; width:100px; text-align:left;">
        <div style="height:28px; padding-left:10px;">serial</div>
        <div style="height:28px; padding-left:10px;">cloud_point</div>
      </div>
    </div>
  </div>
</div>
""",
    "GPS": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:250px; font-size:12px;">
      <div style="position:absolute; top:45px; left:70px;
        width:120px; height:160px; background:#16a085; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        GPS Module
      </div>
      <div style="position:absolute; right:0; top:75px; width:100px; text-align:left;">
        <div style="height:28px; padding-left:10px;">serial</div>
        <div style="height:28px; padding-left:10px;">nmea_data</div>
      </div>
    </div>
  </div>
</div>
""",
    "Ultrasonic_sensor": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:200px; font-size:12px;">
      <div style="position:absolute; top:30px; left:70px; width:120px; height:120px; background:#d35400; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Ultrasonic
      </div>
      <div style="position:absolute; left:0; top:40px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">Trigger</div>
      </div>
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Echo</div>
      </div>
    </div>
  </div>
</div>
""",
    "navigation_input": "<div class=\"box\"><p>Cache_ip_address</p><input class=\"center\" type=\"text\" id=\"nav_input_1\"><p>Target_Location</p><input class=\"center\" type=\"text\" id=\"nav_input_2\"><p>Port</p><input class=\"center\" type=\"text\" id=\"nav_input_3\"><select id=\"nav_input_mode\"><option value=\"manual\">Manual</option><option value=\"auto\">Autonomous</option></select><p>subscribe: map_data</p><p>publish: navigation_status</p></div></div>",
    "Navigation_visualizer":"""
                <div>
         <div class="title-box">Preview (drag here)</div>
        <div class="box" style="padding:0;">
         <iframe 
           src="https://roboreactor.com/Navigation_system/{{profile_data}}"
           width="800"
           height="800"
           style="border:1px solid #ccc;">
         </iframe>
      </div>
    </div>
  """
  },
  "I2C_multiplexer":{
      "I2C_multiplexer": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:180px; font-size:12px;">
      <div style="position:absolute; top:35px; left:70px; width:120px; height:110px; background:#8e44ad; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4); font-weight:bold;">
        I2C MUX
      </div>
      <div style="position:absolute; left:0; top:50px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">I2C In</div>
      </div>
      <div style="position:absolute; right:0; top:50px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">I2C Out</div>
      </div>
    </div>
  </div>
</div>
"""
  }
  ,
  "Sensors": {
    
    "IMU": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:200px; font-size:12px;">
      <div style="position:absolute; top:30px; left:70px; width:120px; height:120px; background:#9b59b6; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        IMU Sensor
      </div>
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">I2C</div>
        <div style="height:25px; padding-left:10px;">Gyro</div>
        <div style="height:25px; padding-left:10px;">Mag</div>
      </div>
    </div>
  </div>
</div>
""",
"Ultrasonic_sensor": """
<div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:200px; font-size:12px;">

      <!-- SENSOR BODY -->
      <div style="
          position:absolute;
          top:30px;
          left:70px;
          width:120px;
          height:120px;
          background:#d35400;
          color:white;
          display:flex;
          align-items:center;
          justify-content:center;
          text-align:center;
          border-radius:8px;
          box-shadow:0 0 10px rgba(0,0,0,0.4);
      ">
        Ultrasonic
      </div>

      <!-- OUTPUT (Sensor → MCU) -->
      <div style="position:absolute; left:0; top:50px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">Echo</div>
        <div style="height:25px; padding-right:10px;">Distance</div>
      </div>

      <!-- INPUT (MCU → Sensor) -->
      <div style="position:absolute; right:0; top:50px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Trigger</div>
      </div>

    </div>
  </div>
</div>
"""
,
    "Distance_sensor": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">
      <div style="position:absolute; top:25px; left:70px; width:120px; height:100px; background:#e67e22; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Distance
      </div>
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Analog</div>
      </div>
    </div>
  </div>
</div>
""",
    "Force_sensor": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">
      <div style="position:absolute; top:25px; left:70px; width:120px; height:100px; background:#e74c3c; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Force/Pressure
      </div>
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Analog</div>
      </div>
    </div>
  </div>
</div>
""",
    "Proximity_sensor": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">
      <div style="position:absolute; top:25px; left:70px; width:120px; height:100px; background:#f1c40f; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Proximity
      </div>
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Digital</div>
      </div>
    </div>
  </div>
</div>
""",
    "Encoder": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">
      <div style="position:absolute; top:25px; left:70px; width:120px; height:100px; background:#1abc9c; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Encoder
      </div>
      <div style="position:absolute; left:0; top:40px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">VCC</div>
        <div style="height:25px; padding-right:10px;">GND</div>
      </div>
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Digital</div>
        <div style="height:25px; padding-left:10px;">Digital</div>
      </div>
    </div>
  </div>
</div>
""",
    "Audio_amplifier": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:180px; font-size:12px;">
      <div style="position:absolute; top:35px; left:70px; width:120px; height:110px; background:#e74c3c; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4); font-weight:bold;">
        Audio Amp
      </div>
      <div style="position:absolute; left:0; top:50px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">VCC</div>
        <div style="height:25px; padding-right:10px;">GND</div>
        <div style="height:25px; padding-right:10px;">In</div>
      </div>
      <div style="position:absolute; right:0; top:50px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Speaker+</div>
        <div style="height:25px; padding-left:10px;">Speaker-</div>
      </div>
    </div>
  </div>
</div>
""",
    "USB_sound_card": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:180px; font-size:12px;">
      <div style="position:absolute; top:35px; left:70px; width:120px; height:110px; background:#3498db; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4); font-weight:bold;">
        USB Audio
      </div>
      <div style="position:absolute; right:0; top:50px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Serial Out</div>
        <div style="height:25px; padding-left:10px;">Audio Out</div>
      </div>
    </div>
  </div>
</div>
""",
    "Microphone": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">
      <div style="position:absolute; top:25px; left:70px; width:120px; height:100px; background:#f39c12; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Microphone
      </div>
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Analog</div>
      </div>
    </div>
  </div>
</div>
""",
    "Speaker": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">
      <div style="position:absolute; top:25px; left:70px; width:120px; height:100px; background:#95a5a6; color:white; display:flex; align-items:center; justify-content:center; text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Speaker
      </div>
      <div style="position:absolute; left:0; top:40px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">In+</div>
        <div style="height:25px; padding-right:10px;">In-</div>
      </div>
    </div>
  </div>
</div>
"""
  },
  "Single_Board_computer":{
       "SBC_node":"""
        <div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">

    <div style="position:relative; width:260px; height:250px; font-size:12px;">

      <!-- CHIP BODY -->
      <div style="
          position:absolute;
          top:45px;
          left:70px;
          width:120px;
          height:160px;
          background:#34495e;
          color:white;
          display:flex;
          align-items:center;
          justify-content:center;
          text-align:center;
          border-radius:8px;
          box-shadow:0 0 10px rgba(0,0,0,0.4);
      ">
        {{name}}
      </div>

      <!-- LEFT SIDE (INPUTS / DATA SOURCES) -->
      <div style="position:absolute; left:0; top:55px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">Serial</div>
        <div style="height:28px; padding-right:10px;">Camera</div>
        <div style="height:28px; padding-right:10px;">UART</div>
        <div style="height:28px; padding-right:10px;">GPIO</div>
        <div style="height:28px; padding-right:10px;">I2C</div>
        <div style="height:28px; padding-right:10px;">SPI</div>
        <div style="height:28px; padding-right:10px;">CSI</div>
        <div style="height:28px; padding-right:10px;">I2S</div> 
      </div>

      <!-- RIGHT SIDE (SERVICES / OUTPUTS) -->
      <div style="position:absolute; right:0; top:55px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">Logic</div>
        <div style="height:28px; padding-left:10px;">HTTP Node</div>
      </div>

    </div>

  </div>
</div>
       
    """
 },
 "Microcontroller":{
       "mcus":
       """
        
<div class="box" style="font-size:13px;">

  <!-- AUTO HEIGHT CONTAINER -->
  <div style="
      position:relative;
      width:260px;
      font-size:12px;
      padding:10px 0;
  ">

    <!-- FLEX ROW -->
    <div style="
        display:flex;
        justify-content:space-between;
        align-items:flex-start;
    ">

      <!-- LEFT SIDE -->
      <div style="width:70px; text-align:right;">
        <div style="min-height:28px; padding-right:10px;">UART</div>
        <div style="min-height:28px; padding-right:10px;">Servo</div>
        <div style="min-height:28px; padding-right:10px;">PWM</div>
        <div style="min-height:28px; padding-right:10px;">Digital</div>
        <div style="min-height:28px; padding-right:10px;">DAC</div>
        <div style="min-height:28px; padding-right:10px;">Analog</div>
          <div style="min-height:28px; padding-right:10px;">I2C</div>
        <div style="min-height:28px; padding-right:10px;">CAN</div>
        <div style="min-height:28px; padding-right:10px;">SPI</div>
      </div>

      <!-- CHIP BODY -->
      <div style="
          width:120px;
          min-height:160px;
          background:#2c3e50;
          color:white;
          display:flex;
          align-items:center;
          justify-content:center;
          text-align:center;
          border-radius:8px;
          box-shadow:0 0 10px rgba(0,0,0,0.4);
          padding:10px;
      ">
        {{name}}
      </div>

      <!-- RIGHT SIDE -->
      <div style="width:70px; text-align:left;">
        <div style="min-height:28px; padding-left:10px;">
          serial_output
        </div>
      </div>

    </div>

  </div>
</div>
"""
 },
 "Communication_system": {
    "Cellular_LTE": """
<div>
  <div class="title-box">{{name}}</div>

  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:200px; font-size:12px;">

      <div style="position:absolute; top:40px; left:70px;
        width:120px; height:120px;
        background:#2980b9; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px;
        box-shadow:0 0 10px rgba(0,0,0,0.4);">
        LTE Module
      </div>

      <!-- INPUT -->
      <div style="position:absolute; left:0; top:70px; width:70px; text-align:right;">
        <div style="height:28px; padding-right:10px;">UART</div>
        <div style="height:28px; padding-right:10px;">SIM</div>
      </div>

      <!-- OUTPUT -->
      <div style="position:absolute; right:0; top:70px; width:70px; text-align:left;">
        <div style="height:28px; padding-left:10px;">Internet</div>
        <div style="height:28px; padding-left:10px;">HTTP</div>
      </div>

    </div>
  </div>
</div>
"""
},
"Audio_system": {

  "Audio_amplifier": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:180px; font-size:12px;">

      <div style="position:absolute; top:35px; left:70px;
        width:120px; height:110px; background:#e74c3c; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Audio Amp
      </div>

      <!-- INPUT -->
      <div style="position:absolute; left:0; top:50px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">Audio In</div>
        <div style="height:25px; padding-right:10px;">VCC</div>
        <div style="height:25px; padding-right:10px;">GND</div>
      </div>

      <!-- OUTPUT -->
      <div style="position:absolute; right:0; top:50px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Speaker+</div>
        <div style="height:25px; padding-left:10px;">Speaker-</div>
      </div>

    </div>
  </div>
</div>
""",

  "USB_sound_card": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:180px; font-size:12px;">

      <div style="position:absolute; top:35px; left:70px;
        width:120px; height:110px; background:#3498db; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        USB Audio
      </div>

      <!-- INPUT -->
      <div style="position:absolute; left:0; top:60px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">USB</div>
      </div>

      <!-- OUTPUT -->
      <div style="position:absolute; right:0; top:50px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Audio Out</div>
        <div style="height:25px; padding-left:10px;">Mic In</div>
      </div>

    </div>
  </div>
</div>
""",

  "Microphone": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">

      <div style="position:absolute; top:25px; left:70px;
        width:120px; height:100px; background:#f39c12; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Microphone
      </div>

      <!-- OUTPUT -->
      <div style="position:absolute; right:0; top:40px; width:70px; text-align:left;">
        <div style="height:25px; padding-left:10px;">Analog</div>
        <div style="height:25px; padding-left:10px;">I2S</div>
      </div>

    </div>
  </div>
</div>
""",

  "Speaker": """
<div>
  <div class="title-box">{{name}}</div>
  <div class="box" style="font-size:13px;">
    <div style="position:relative; width:260px; height:150px; font-size:12px;">

      <div style="position:absolute; top:25px; left:70px;
        width:120px; height:100px; background:#95a5a6; color:white;
        display:flex; align-items:center; justify-content:center;
        text-align:center; border-radius:8px; box-shadow:0 0 10px rgba(0,0,0,0.4);">
        Speaker
      </div>

      <!-- INPUT -->
      <div style="position:absolute; left:0; top:40px; width:70px; text-align:right;">
        <div style="height:25px; padding-right:10px;">Audio+</div>
        <div style="height:25px; padding-right:10px;">Audio-</div>
      </div>

    </div>
  </div>
</div>
"""
}
 
}
def find_mapping_node(class_name):
    # Get template from nested categories first
    for cat in mapping_node:
        if isinstance(mapping_node[cat], dict):
            if class_name in mapping_node[cat]:
                return mapping_node[cat][class_name]
    
    # Check top-level keys
    if class_name in mapping_node:
        return mapping_node[class_name]
        
    return "<div>Default Node: " + str(class_name) + "</div>"

def create_node(node_id,name,node_class,html,inputs,outputs,pos_x,pos_y,data=None):

    return {"id": node_id,"name": name,"data": data or {},"class": node_class,"html": html,"typenode": False,"inputs": inputs,"outputs": outputs,"pos_x": pos_x,"pos_y": pos_y}
def output_connection(target_node, target_input):
    
    return {"node": str(target_node),"output": target_input}

def input_connection(source_node, source_output):
    return {"node": str(source_node),"input": source_output}



#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
async def Environmental_requirement_design(payload_data):
    email = payload_data.get('email')
    project_name = payload_data.get('project_name')
    #requirement = ["Building a humanoid robot with advanced features like autonomous control, speech recognition, vision system, navigation, and sensory feedback requires a comprehensive approach. Here's a list of components and topics to consider in sequence:", '**Topic 1: Body and Structure**', "* Frame: Aluminum or carbon fiber for the main structure\n* Actuators:\n\t+ Servo motors for hands and feet (2 each)\n\t+ Hydraulic or pneumatic actuators for legs (2 each)\n\t+ Exoskeleton-style actuators for torso support (optional)\n* Materials:\n\t+ Lightweight alloys (e.g., aluminum, carbon fiber)\n\t+ Durable materials (e.g., steel, titanium) for joints and attachment points\n* Dimensions: Design the robot's dimensions to accommodate the actuators, sensors, and other components", '**Topic 2: Electronic Componentry**', '* Central Processing Unit (CPU): High-performance processor for processing tasks (e.g., NVIDIA Tegra X1, Intel Core i7)\n* Memory:\n\t+ RAM: 8-16 GB for system operations\n\t+ Storage: 128-256 GB SSD or HDD for software and data storage\n* Power Supply: Efficient power supply unit (PSU) for reliable operation (e.g., 12V, 24V)\n* Communication:\n\t+ Wi-Fi or Bluetooth module for wireless connectivity\n\t+ Ethernet port for wired connection', '**Topic 3: Autonomy and Control**', '* Operating System: Custom OS or a Linux-based distribution (e.g., Ubuntu) for software development\n* Autonomous Systems:\n\t+ Computer Vision Library (OpenCV) for image processing and object detection\n\t+ Machine Learning Frameworks (e.g., TensorFlow, PyTorch) for autonomous navigation and decision-making\n\t+ GPS and IMU sensors for localization and tracking\n* Control Algorithms:\n\t+ PID controllers for motor control\n\t+ Model Predictive Control (MPC) algorithms for optimal motion planning', '**Topic 4: Speech Recognition**', '* Microphone: High-quality microphone for speech recognition (e.g., USB condenser mic)\n* Speech Recognition Software:\n\t+ Cloud-based services (e.g., Google Cloud Speech-to-Text, Microsoft Azure Speech Services)\n\t+ Local machine learning frameworks (e.g., TensorFlow, PyTorch) for custom models\n* Natural Language Processing (NLP): Implement NLP techniques to improve speech recognition accuracy', '**Topic 5: Vision System**', '* Camera:\n\t+ High-resolution camera module (e.g., Sony IMX294 or Sony IMX335)\n\t+ Wide-angle lens for better scene coverage\n* Image Processing Software:\n\t+ OpenCV library for image processing and object detection\n\t+ Machine learning frameworks (e.g., TensorFlow, PyTorch) for custom models\n* Object Detection Algorithms:\n\t+ YOLO (You Only Look Once) or SSD (Single Shot Detector) for real-time object detection', '**Topic 6: Navigation System**', '* LIDAR or Sensor Suite:\n\t+ High-resolution LIDAR sensor (e.g., Velodyne HDL-32E)\n\t+ Camera-based navigation system with image processing software\n* Mapping and Localization:\n\t+ SLAM (Simultaneous Localization and Mapping) algorithm for mapping and localization\n\t+ GPS and IMU sensors for additional data fusion', '**Topic 7: Tactile Sensors**', '* Sensor Type:\n\t+ Force-sensitive resistors (FSR) or capacitive touch sensors\n\t+ Tactile force transducers for precise measurement\n* Placement:\n\t+ Place tactile sensors in joints, hands, and feet to monitor contact forces\n* Signal Processing:\n\t+ Analog-to-digital converter (ADC) for signal processing\n\t+ Machine learning frameworks (e.g., TensorFlow, PyTorch) for custom models', '**Topic 8: Power and Cooling**', '* Power Supply:\n\t+ High-capacity battery or power conditioning unit (PCU)\n\t+ Efficient power supply design for reliable operation\n* Cooling System:\n\t+ Heat sinks for electronics cooling\n\t+ Fans or air cooling systems for temperature regulation', 'This list provides a comprehensive overview of the components and topics required to build a humanoid robot with autonomous control, speech recognition, vision system, navigation, and tactile sensors. Please note that this is not an exhaustive list, and additional components may be necessary depending on your specific requirements and design choices.']
    reqdat = requests.get(f"{SERVICE_URLS['storage']}/total_selected").json()
    print(reqdat)
    
    if email not in reqdat:
        return {"error": f"Email {email} not found in total_selected"}
    if project_name not in reqdat[email]:
        return {"error": f"Project {project_name} for {email} not found in total_selected"}
        
    extract_internal = reqdat[email][project_name] 
    requirement = reqdat[email].get('requirement', "No requirement provided")
    #requirement = "I want to built a 6 legs robot with 2 arms to pick up object and it has computer vision and compter on board for autonomouse task processing and navigation system and it can fly and diving under water and it has high capacity battery"
    print(requirement)
    for catego in list(extract_internal):
         #print(catego,extract_internal[catego],str(type(extract_internal[catego])).split("<class ")[1].split(">")[0])
         typeof_data = str(type(extract_internal[catego])).split("<class ")[1].split(">")[0]      
         if typeof_data  == "'list'":
             print("List type components selection")
         if typeof_data == "'str'":
                
                if catego == "Motion_system": 
                     print("Checking the driver module and compare with the joint requirement")   
                     try:
                          dataanalytic = {"email":email,"command":"From this  requirement of this robot '"+requirement+"' what this robot structure look like if not include propulsion only manipulators or legs in animal kingdom or just industrial robot answer just 1 animal in design term of biomimetic robot with reasonable to task"}
                          llama = requests.post(f"{SERVICE_URLS['component_request']}/components_request",json=dataanalytic).json() 
                          print("Robot structure : ",llama[email])       
                     except:
                           print("Error request AI server")  
                     robot_strucdescp = llama[email]
                     #Sending the data of the robot description to save in the main server to using in the robot reature type and structure
                     structdescp = {"email":email,"project_name":project_name,"robot_description":robot_strucdescp} 
                     reqdescp = requests.post(f"{SERVICE_URLS['storage']}/store_robot_description",json=structdescp).json() #getting the robot description 
                     #print(robot_strucdescp)
                     #Classify type of robot from the description of robot 
                     robot_type  = requests.get(f"{SERVICE_URLS['storage']}/robot_type").json() #Getting the robot type 
                     robot_prop  = requests.get(f"{SERVICE_URLS['storage']}/robot_prop").json() #Getting the robot property 
                     anatomy_select = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"From this robot description "+robot_strucdescp+" select the type of robot based on the decription and capability to choose what is the robot type from this list "+str(list(robot_type))+" answer in short answer."}).json()
                     anatomyselect =  anatomy_select[email]
                     robotslectanatomy = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':anatomyselect,'ref_data':list(robot_type)}}).json()
                     print("Selected robot type anatomy: ",robotslectanatomy['max_command'])
                     robottype_structure = robot_type[robotslectanatomy['max_command']] #Get the robot type structure 
                     print("Robot JSON form structure: ",robottype_structure)
                     #Sending the post request to store the current robot type structure requirement  
                     robotpayloadstruct = {"email":email,"project_name":project_name,"anatomy_robot":{anatomyselect:robottype_structure}}
                     reqanatomy = requests.post(f"{SERVICE_URLS['storage']}/store_robotanatomy",json=robotpayloadstruct).json() #Sending the robot payload structure to store inside the list 
                    
                     envjson = json.dumps({"environment": 
                                          {"type": "Aquatic", "depth": [0, 10, 20, 30],
                                            "temperature": [10, 25, 35, 45], 
                                            "salinity": [0, 3.5, 4, 5], "pressure": [0, 100, 200, 300],
                                              "visibility": ["Good", "Fair", "Poor"], 
                                              "obstacles": ["None", "Rocks", "Coral", "Sunken ships"]}, 
                                              "robot_operations": [{"operation_name": "Diving", "duration": [10, 30, 60], "speed": [5, 10, 15]},
                                                                    {"operation_name": "Flying", "duration": [10, 30, 60], "speed": [20, 40, 60]}, 
                                                                    {"operation_name": "Manipulation", "duration": [30, 90, 180], "precision": ["High", "Medium", "Low"]}]})
                     #environment_struct = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"From this description "+requirement+" what is environment that robot working selected based on requirement analytic of operation in Aerial , Terrain, Aquatic choose based on description. Answer in form of this json format no explaination text just answer in JSON here is example template format "+envjson}).json()
                     listops = {"Aviation":{"Propeller":{"Flight_control":"Flight control with ","Driver_board":"BLDC-motor driver","BLDC motor":"BLDC motor"}},"Aquatic":{"Propeller":{"Driver board":"BLDC-motor driver","Motor type":"BLDC summersible motor"}},"Extraterrestrial":{"Driver_board":{"Propulsion":"Plasma MHD"}},"Manipulator":{"Robotics arm":{"Servo multiplexer":{"custom_motor":{"Motor":["BLDC-motor","DC-motor","Stepper-motor"],"Feedback sensor":["Magnetic encoder","Optical encoder"]}}}},"Terrestrial":{"Servo multiplexer":{"custom_motor":{"Motor":["BLDC-motor","DC-motor","Stepper-motor"],"Feedback sensor":["Magnetic encoder","Optical encoder"]}}}}
                     environment_struct = gemini_with_fallback({"email":email,"command":"From this description "+requirement+" what is environment that robot working selected based on requirement analytic of operation in Aerial , Terrain, Aquatic choose based on description. Answer in form of this json format no explaination text just answer in JSON not list here is example template format "+envjson+" the operation name is only in range"+str(list(listops))}, email)
                     print("Extracting the environment_structure",environment_struct[email],type(environment_struct[email]))
                     #Json struct converter
                     #robotdescp_json =  json.loads(environment_struct[email])
                     robotjson_descp = None
                     try:
                         robotjson_descp = extract_json_from_text(environment_struct[email])
                     except:
                         try:
                             robotjson_descp = extract_json_from_text("["+environment_struct[email])[0]
                         except:
                             try:
                                 dataedit = environment_struct[email]+"}"
                                 robotjson_descp = extract_json_from_text(dataedit)
                             except Exception as e:
                                 print(f"Failed to parse robot structure JSON: {e}")

                     if robotjson_descp:
                         print("Load structure json description: ", robotjson_descp, type(robotjson_descp))
                         jsonoperation = robotjson_descp
                         typedata = None
                         if isinstance(robotjson_descp, list):
                             print("List detected")
                             typedata = "list"
                             json_to_pass = jsonoperation[0]
                         elif isinstance(robotjson_descp, dict):
                             print("Dictionary detected")
                             typedata = "dict"
                             json_to_pass = jsonoperation
                         if typedata:
                             Select_propulsion_actuator(email, project_name, typedata, extract_internal, catego, json_to_pass, listops, robotslectanatomy["max_command"], robot_strucdescp, robottype_structure)
                        



async def Sensor_selectsearchbased_environmentaldriven(sensor_data): 
                           #email,project_name,robot_strucdescp
                           email = sensor_data.get('email') #getting the email data 
                           project_name = sensor_data.get('project_name') #getting project name
                           robot_strucdescp = sensor_data.get('requirement') #get the requirement 
                           print("Robot description:",robot_strucdescp)
                           
                           # Fetch robot anatomy for precise IMU and sensor placement
                           try:
                               robot_anatomy_res = requests.get(f"{SERVICE_URLS['storage']}/get_robot_anatomy").json()
                               robot_anatomy = robot_anatomy_res.get(email, {}).get(project_name, {})
                               print("Robot anatomy for sensor selection:", robot_anatomy)
                           except Exception as e:
                               print("Error fetching robot anatomy:", e)
                               robot_anatomy = {}
                           sensorref_json = """
                                 ```
                                {
                                    "Sensors": {
                                     "Sensors & navigation": [
                                     "IMU (Inertial Measurement Unit)",
                                     "Depth Sensor"
                                ],
                                "Navigation":["GPS"]
                                    "Touch Sensing": [
                                    "Water Pressure Sensors",
                                    "Electrostatic Sensors"
                               ],
                               "Environmental Monitoring": [
                               "Thermocouple",
                               "Humidity Sensor"
                              ],
                              "Vision System": [
                                  "Camera"
                                  ]
                                }
                              }
                            ```
                           """
                           
                           select_senseenv = {"email":email,"command":"From this robot description select the list of sensor that this robot require from this description '"+robot_strucdescp+"' choose IMU ,Navigation and mapping sensor and include IMU into every robot that need stabilization , and other kind of sensor by each category and map into JSON like this format"+sensorref_json+"only answer no explaination"}
                           #ollama run requests components 
                           select_sensorsenv = requests.post(f"{SERVICE_URLS['component_request']}/components_request",json=select_senseenv).json() 
                           #print("Select sensors from  robot description: ",select_sensorsenv[email]) 
                           #Hashing and iterest the JSON nested and running the loop to iterrate semantic search 
                           try:
                                mapsensor_json = json.loads(select_sensorsenv[email].split("```")[1])
                                
                           except:
                                print("Use alaternative mapping")
                                mapsensor_json = extract_json_from_text(select_sensorsenv[email]) #getting the robot json structure 

                           print("Sensor Json format: ",mapsensor_json,type(mapsensor_json)) #Mapping the sensor into the json format data 
                           
                           # Fetch all available sensor components once
                           res_all_sensors = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                                          json={"email":email, "project_name":project_name, "category":"Sensors"}).json()
                           list_sensors_all = res_all_sensors.get(email, [])
                           print("All available sensors:", list_sensors_all)

                           # Handle IMU selection specifically if stabilization is needed
                           if "stabilization" in robot_strucdescp.lower() or "stable" in robot_strucdescp.lower():
                               imu_prompt = f"From this list of sensors: {list_sensors_all}, select the most suitable IMU (Inertial Measurement Unit) or Gyroscope for a robot described as: '{robot_strucdescp}'. Answer with ONLY the component name from the list. No explanation."
                               select_imu_resp = gemini_with_fallback({"email":email, "command": imu_prompt}, email)
                               imu_raw = select_imu_resp.get(email, "")
                               matched_imu_res = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                             json={email: {"project_name":project_name, 'command':imu_raw, 'ref_data':list_sensors_all}}).json()
                               matched_imu = matched_imu_res.get('max_command')
                               if matched_imu:
                                   print("Selected IMU for stabilization:", matched_imu)
                                   if "Sensors" not in storeselect_sensor:
                                       storeselect_sensor["Sensors"] = []
                                   if matched_imu not in storeselect_sensor["Sensors"]:
                                       storeselect_sensor["Sensors"].append(matched_imu)

                           listcatsensor = ['Motion & Navigation', 'Navigation and Mapping', 'Touch Sensing', 'Environmental Monitoring']
                           sensormap = mapsensor_json
                           for cr in list(sensormap.get('Sensors', {})):
                               if cr in listcatsensor:
                                   for cte in sensormap['Sensors'][cr]:
                                       if "IMU" in cte.upper() or "INERTIAL" in cte.upper():
                                           continue # IMU handled above
                                       
                                       print(f"Selecting sensor for category '{cr}', type '{cte}'")
                                       # Match subcategory to existing assets
                                       req_assets = requests.post(f"{SERVICE_URLS['component_extract']}/post_assets_dir", 
                                                                json={"email":email, "project_name":project_name}).json().get(email, {}).get(project_name, [])
                                       matched_cat_res = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                                     json={email: {"project_name":project_name, 'command':cr, 'ref_data':req_assets}}).json()
                                       selected_cat = matched_cat_res.get('max_command', "Sensors")
                                       
                                       # Select component from matched category
                                       comp_list_res = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                                                   json={"email":email, "project_name":project_name, "category":selected_cat}).json()
                                       comp_list = comp_list_res.get(email, [])
                                       
                                       select_comp_prompt = f"Select one component from this list: {comp_list} that best matches the sensor type '{cte}' for a robot described as: '{robot_strucdescp}'. Answer ONLY with the component name. No explanation."
                                       selected_comp_resp = gemini_with_fallback(
                                                                        json={"email":email, "command": select_comp_prompt}).json()
                                       selected_comp_raw = selected_comp_resp.get(email, "")
                                       
                                       matched_comp_res = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                                      json={email: {"project_name":project_name, 'command':selected_comp_raw, 'ref_data':comp_list}}).json()
                                       matched_comp = matched_comp_res.get('max_command')
                                       
                                       if matched_comp:
                                           print(f"Matched component: {matched_comp}")
                                           if selected_cat not in storeselect_sensor:
                                               storeselect_sensor[selected_cat] = []
                                           if matched_comp not in storeselect_sensor[selected_cat]:
                                               storeselect_sensor[selected_cat].append(matched_comp)

                           print("Updated sensor to robot part selection", storeselect_sensor)
                           print("Subcategory sensor  and sensor model matching: ",subcategory_sensor)
                           store_communincation = {}  #store the communication protocol require here mapping with the model component require 
                           for cl in list(storeselect_sensor['Sensors']):
                                    print("components sensor selected: ",cl.split(".")[0])
                                       #AI classify the communicatoin protocol    

                                    try:
                                       listprotocol = ["I2C","CAN-bus","SPI","UART","serial"]
                                       #sensor_commu = requests.post(f"{SERVICE_URLS['component_request']}/components_request",json={"email":email,"command":"From this component "+cl+" what is the communication support this component answer in just protocol in this list only one "+str(listprotocol)+" select just one answer in text for example I2C or SPI or UART etc no need explaination"}).json() 
                                       sensor_commu  = gemini_with_fallback({"email":email,"command":"From this component "+cl+" what is the communication support this component answer in just protocol in this list only one "+str(listprotocol)+" select just one answer in text for example I2C or SPI or UART etc no need explaination"}, email)
                                       print("Getting the list communication: ",sensor_commu[email])
                                       #checking the answer by searching the component data in gemini 
                                       # Number of the component require estimate from the robot description and anatomy
                                       imu_logic = ""
                                       if "IMU" in cl.upper() or "GYRO" in cl.upper() or "ACCEL" in cl.upper():
                                           imu_logic = f"For this IMU/Gyro/Accelerometer ({cl}), calculate the quantity based on the robot anatomy: {robot_anatomy}. Place an IMU on each major appendage (arm, leg, wing) and on the main torso for full stabilization. Count how many IMUs are needed in total."
                                       
                                       quantity_prompt = f"""
                                       Based on the robot description: '{robot_strucdescp}' 
                                       and its anatomy structure: {robot_anatomy}, 
                                       {imu_logic}
                                       For Touch sensors, count based on the number of fingertips or contact surfaces mentioned.
                                       For other sensors, consider the use case.
                                       
                                       How many '{cl}' components are required?
                                       Answer with a single digit number only.
                                       """
                                       
                                       sensor_quantity = gemini_with_fallback({"email":email,"command": quantity_prompt}, email)
                                       print("Get the component quantity:", cl, sensor_quantity[email]) 
                                       
                                       qty_text = re.sub(r'[^0-9]', '', sensor_quantity[email])
                                       compquant = int(qty_text) if qty_text else 1
                                       #Store optimized_selection
                                       print(email,project_name,"Sensors",cl,sensor_commu[email],sensor_quantity[email])
                                       if compquant != 0:
                                                  Selection_optimizedlist(email,project_name,"Sensors",cl,re.sub(r'\n', '',sensor_commu[email]),compquant)
                                              
                                    except:
                                        print("Error checking the sensor communication ")                       
                          
                          
                           #Counting the quantity require for the robot anatimy 
                           print("Store select sensor: ",Optimized_selection)
                           #Post store the optimized selection data to the server
                           getoptimized = requests.get(f"{SERVICE_URLS['storage']}/get_optimize_select").json()
                           return {email:{project_name:getoptimized}}
                                           
async def Navigation_selectsearchbased_environmentaldriven(nav_data):
    email = nav_data.get('email')
    project_name = nav_data.get('project_name')
    robot_strucdescp = nav_data.get('requirement')
    print("Navigation selection based on robot description:", robot_strucdescp)
    
    try:
        # Fetch available navigation components
        res_nav = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                json={"email":email, "project_name":project_name, "category":"Navigation_system"}).json()
        list_navcomp = res_nav.get(email, [])
        
        # Fetch available sensor components
        res_sensor = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                   json={"email":email, "project_name":project_name, "category":"Sensors"}).json()
        list_sensorcomp = res_sensor.get(email, [])
        
        print("List navigation components: ", list_navcomp)
        print("List sensor components: ", list_sensorcomp)

        prompt = f"""
        Analyze this robot description: '{robot_strucdescp}'.
        Based on this, select the most suitable navigation and sensor components from the provided lists.
        
        Navigation Components: {list_navcomp}
        Sensor Components: {list_sensorcomp}
        
        Return a JSON object mapping the selected components to their functional roles and quantities.
        The format MUST be:
        {{
            "Navigation_System": {{
                "Primary_Controller": {{"name": "component_name_from_nav_list", "quantity": 1}},
                "Assisting_Sensors": [
                    {{"name": "component_name_from_sensor_list", "quantity": 1}},
                    ...
                ]
            }}
        }}
        Only return the JSON, no explanation.
        """
        
        payloadnav = {"email":email, "command": prompt}
        resp = gemini_with_fallback(payloadnav, payloadnav.get('email'))
        raw_text = resp.get(email, "")
        print("Gemini Navigation Selection:", raw_text)
        
        mapping_candidates = extract_json_from_text(raw_text)
        if mapping_candidates:
            mapping = mapping_candidates[0]
            print("Parsed Navigation Mapping:", mapping)
            if mapping and "Navigation_System" in mapping:
                nav_sys = mapping["Navigation_System"]
                primary_obj = nav_sys.get("Primary_Controller")
                sensors_obj = nav_sys.get("Assisting_Sensors", [])
                
                primary = primary_obj.get("name") if isinstance(primary_obj, dict) else primary_obj
                primary_qty = primary_obj.get("quantity", 1) if isinstance(primary_obj, dict) else 1
                
                print("Primary Controller identified:", primary, "Quantity:", primary_qty)
                print("Assisting Sensors identified:", sensors_obj)
                
                listprotocol = ["I2C","CAN-bus","SPI","UART","serial"]
                
                # Process Primary Controller
                if primary:
                    print("Matching Navigation Controller:", primary)
                    match_data = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                              json={email: {"project_name":project_name, 'command':primary, 'ref_data':list_navcomp}}).json()
                    matched_primary = match_data.get('max_command')
                    print("Matched Navigation Controller:", matched_primary)
                    if matched_primary:
                        comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", 
                                                  json={"email":email, "command":f"What is the communication protocol for the electronic component '{matched_primary}'? Based on its model name, select the most likely protocol from this list: {listprotocol}. Answer ONLY with the protocol name. Do not provide any explanation."}).json()
                        protocol = comm_resp.get(email, "UART").strip()
                        print("Protocol for Navigation Controller:", protocol)
                        Selection_optimizedlist(email, project_name, "Navigation_system", matched_primary, protocol, primary_qty)
                
                # Process Assisting Sensors
                if isinstance(sensors_obj, list):
                    for s_item in sensors_obj:
                        s = s_item.get("name") if isinstance(s_item, dict) else s_item
                        s_qty = s_item.get("quantity", 1) if isinstance(s_item, dict) else 1
                        
                        print("Matching Assisting Sensor:", s, "Quantity:", s_qty)
                        match_data = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                  json={email: {"project_name":project_name, 'command':s, 'ref_data':list_sensorcomp}}).json()
                        matched_sensor = match_data.get('max_command')
                        print("Matched Assisting Sensor:", matched_sensor)
                        if matched_sensor:
                            comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", 
                                                      json={"email":email, "command":f"What is the communication protocol for the electronic component '{matched_sensor}'? Based on its model name, select the most likely protocol from this list: {listprotocol}. Answer ONLY with the protocol name. Do not provide any explanation."}).json()
                            protocol = comm_resp.get(email, "I2C").strip()
                            print("Protocol for Assisting Sensor:", protocol) 
                            Selection_optimizedlist(email, project_name, "Sensors", matched_sensor, protocol, s_qty)
        else:
            print("No valid JSON mapping found in Gemini response.")
                    
        # Return optimized selection
        getoptimized = requests.get(f"{SERVICE_URLS['storage']}/get_optimize_select").json()
        return {email: {project_name: getoptimized}}
        
    except Exception as e:
        print("Error in Navigation_selectsearchbased_environmentaldriven:", e)
        return {"error": str(e)}
async def Vision_selectsearchbased_environmentaldriven(vision_data):
    email = vision_data.get('email')
    project_name = vision_data.get('project_name')
    robot_strucdescp = vision_data.get('requirement')
    print("Vision selection based on robot description:", robot_strucdescp)
    
    try:
        # Fetch available vision components
        res_vision = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                   json={"email":email, "project_name":project_name, "category":"Vision_system"}).json()
        list_visioncomp = res_vision.get(email, [])
        
        print("List vision components: ", list_visioncomp)

        prompt = f"""
        Analyze this robot description: '{robot_strucdescp}'.
        Based on this, select the most suitable vision components (cameras) from the provided list.
        Provide the quantity for each selected component.
        
        Vision Components: {list_visioncomp}
        
        Return a JSON object mapping the selected components to their functional roles and quantities.
        The format MUST be:
        {{
            "Vision_System": [
                {{"component": "component_name_from_list", "role": "primary/tracking/etc", "quantity": 1}},
                ...
            ]
        }}
        Only return the JSON, no explanation.
        """
        
        payloadvision = {"email":email, "command": prompt}
        resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json=payloadvision).json()
        raw_text = resp.get(email, "")
        print("Gemini Vision Selection:", raw_text)
        
        mapping_candidates = extract_json_from_text(raw_text)
        if mapping_candidates:
            mapping = mapping_candidates[0]
            print("Parsed Vision Mapping:", mapping)
            if mapping and "Vision_System" in mapping:
                vision_list = mapping["Vision_System"]
                
                listprotocol = ["USB","MIPI-CSI","Ethernet","HDMI","serial"]
                
                for item in vision_list:
                    comp_name = item.get("component")
                    qty = item.get("quantity", 1)
                    
                    if comp_name:
                        print("Matching Vision Component:", comp_name)
                        match_data = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                  json={email: {"project_name":project_name, 'command':comp_name, 'ref_data':list_visioncomp}}).json()
                        matched_comp = match_data.get('max_command')
                        print("Matched Vision Component:", matched_comp)
                        
                        if matched_comp:
                            comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", 
                                                      json={"email":email, "command":f"What is the communication protocol for the electronic component '{matched_comp}'? Based on its model name, select the most likely protocol from this list: {listprotocol}. Answer ONLY with the protocol name. Do not provide any explanation."}).json()
                            protocol = comm_resp.get(email, "USB").strip()
                            print("Protocol for Vision component:", protocol)
                            Selection_optimizedlist(email, project_name, "Vision_system", matched_comp, protocol, qty)
                    
        # Return optimized selection
        getoptimized = requests.get(f"{SERVICE_URLS['storage']}/get_optimize_select").json()
        return {email: {project_name: getoptimized}}
        
    except Exception as e:
        print("Error in Vision_selectsearchbased_environmentaldriven:", e)
        return {"error": str(e)}

async def Audio_selectsearchbased_environmentaldriven(audio_data):
    email = audio_data.get('email')
    project_name = audio_data.get('project_name')
    robot_strucdescp = audio_data.get('requirement')
    print("Audio selection based on robot description:", robot_strucdescp)
    
    try:
        # Fetch available audio components
        res_audio = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                   json={"email":email, "project_name":project_name, "category":"Audio_system"}).json()
        list_audiocomp = res_audio.get(email, [])
        
        print("List audio components: ", list_audiocomp)

        prompt = f"""
        Analyze this robot description: '{robot_strucdescp}'.
        Based on this, select the most suitable audio components (USB sound cards, microphones, speakers, amplifiers) from the provided list.
        Provide the quantity for each selected component.
        
        Audio Components: {list_audiocomp}
        
        Return a JSON object mapping the selected components to their functional roles and quantities.
        The format MUST be:
        {{
            "Audio_System": [
                {{"component": "component_name_from_list", "role": "audio_output/speech_recognition/etc", "quantity": 1}},
                ...
            ]
        }}
        Only return the JSON, no explanation.
        """
        
        payloadaudio = {"email":email, "command": prompt}
        resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json=payloadaudio).json()
        raw_text = resp.get(email, "")
        print("Gemini Audio Selection:", raw_text)
        
        mapping_candidates = extract_json_from_text(raw_text)
        if mapping_candidates:
            mapping = mapping_candidates[0]
            print("Parsed Audio Mapping:", mapping)
            if mapping and "Audio_System" in mapping:
                audio_list = mapping["Audio_System"]
                
                listprotocol = ["Analog", "Serial", "I2S"]
                
                for item in audio_list:
                    comp_name = item.get("component")
                    qty = item.get("quantity", 1)
                    
                    if comp_name:
                        print("Matching Audio Component:", comp_name)
                        match_data = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                  json={email: {"project_name":project_name, 'command':comp_name, 'ref_data':list_audiocomp}}).json()
                        matched_comp = match_data.get('max_command')
                        print("Matched Audio Component:", matched_comp)
                        
                        if matched_comp:
                            comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", 
                                                      json={"email":email, "command":f"What is the communication protocol for the electronic component '{matched_comp}'? Based on its model name, select the most likely protocol from this list: {listprotocol}. Answer ONLY with the protocol name. Do not provide any explanation."}).json()
                            protocol = comm_resp.get(email, "USB").strip()
                            print("Protocol for Audio component:", protocol)
                            Selection_optimizedlist(email, project_name, "Audio_system", matched_comp, protocol, qty)
                    
        # Return optimized selection
        getoptimized = requests.get(f"{SERVICE_URLS['storage']}/get_optimize_select").json()
        return {email: {project_name: getoptimized}}
        
    except Exception as e:
        print("Error in Audio_selectsearchbased_environmentaldriven:", e)
        return {"error": str(e)}

async def Communication_selectsearchbased_environmentaldriven(commu_data):
    email = commu_data.get('email')
    project_name = commu_data.get('project_name')
    robot_strucdescp = commu_data.get('requirement')
    print("Communication selection based on robot description:", robot_strucdescp)
    
    try:
        # Fetch available communication components
        res_commu = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                   json={"email":email, "project_name":project_name, "category":"Communication_system"}).json()
        list_commucomp = res_commu.get(email, [])
        
        print("List communication components: ", list_commucomp)

        prompt = f"""
        Analyze this robot description: '{robot_strucdescp}'.
        Based on this, select the most suitable communication components (modules) from the provided list.
        Provide the quantity for each selected component.
        
        Communication Components: {list_commucomp}
        
        Return a JSON object mapping the selected components to their functional roles and quantities.
        The format MUST be:
        {{
            "Communication_System": [
                {{"component": "component_name_from_list", "role": "telemetry/control/etc", "quantity": 1}},
                ...
            ]
        }}
        Only return the JSON, no explanation.
        """
        
        payloadcommu = {"email":email, "command": prompt}
        resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json=payloadcommu).json()
        raw_text = resp.get(email, "")
        print("Gemini Communication Selection:", raw_text)
        
        mapping_candidates = extract_json_from_text(raw_text)
        if mapping_candidates:
            mapping = mapping_candidates[0]
            print("Parsed Communication Mapping:", mapping)
            if mapping and "Communication_System" in mapping:
                commu_list = mapping["Communication_System"]
                
                listprotocol = ["UART","SPI","USB","Ethernet","serial"]
                
                for item in commu_list:
                    comp_name = item.get("component")
                    qty = item.get("quantity", 1)
                    
                    if comp_name:
                        print("Matching Communication Component:", comp_name)
                        match_data = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                  json={email: {"project_name":project_name, 'command':comp_name, 'ref_data':list_commucomp}}).json()
                        matched_comp = match_data.get('max_command')
                        print("Matched Communication Component:", matched_comp)
                        
                        if matched_comp:
                            comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", 
                                                      json={"email":email, "command":f"What is the communication protocol for the electronic component '{matched_comp}' to connect to a host? Based on its model name, select the most likely protocol from this list: {listprotocol}. Answer ONLY with the protocol name. Do not provide any explanation."}).json()
                            protocol = comm_resp.get(email, "UART").strip()
                            print("Protocol for Communication module:", protocol)
                            Selection_optimizedlist(email, project_name, "Communication_system", matched_comp, protocol, qty)
                    
        # Return optimized selection
        getoptimized = requests.get(f"{SERVICE_URLS['storage']}/get_optimize_select").json()
        return {email: {project_name: getoptimized}}
        
    except Exception as e:
        print("Error in Communication_selectsearchbased_environmentaldriven:", e)
        return {"error": str(e)}


def search_function(email,project_name,search):
      try:
          reqsearch = requests.post(f"{SERVICE_URLS['search_service']}/post_regular_search",json={"email":email,"project_name":project_name,"search_data":search+" pdf manual"}).json() 
          print("Search link URL component: ",reqsearch[email]['ref_data'])
          searchweb = reqsearch[email]['ref_data']
          return searchweb
      except:
          print("Sending restart service to restart the search server") 
          #Post restart service here 
          try:
              restart = requests.post(f"{SERVICE_URLS['restart_service']}/restart_search_service",json={"service":"google_search_comps.service"}).json()
              reqsearch = requests.post(f"{SERVICE_URLS['search_service']}/post_regular_search",json={"email":email,"project_name":project_name,"search_data":search+" pdf manual"}).json() 
              print("Search link URL component: ",reqsearch[email]['ref_data'])
              searchweb = reqsearch[email]['snippet_ref']
              return searchweb
          except:
              print("Error restarting the service ")

def duct_search_function(email, project_name, duct_model, thrust_spec=None, voltage_spec=None):
    """
    Dedicated search function for Duct_fan_thruster components.
    Searches for duct fan thruster datasheets, specs and supplier listings
    based on model name and optional thrust/voltage requirements.

    Args:
        email        : user email (used as session key)
        project_name : active project name
        duct_model   : model name or description of the duct fan thruster
        thrust_spec  : optional thrust requirement string (e.g. "500g thrust")
        voltage_spec : optional voltage requirement string (e.g. "12V")

    Returns:
        list of reference URLs/snippets, or empty list on failure
    """
    # Build a targeted search query
    query_parts = [duct_model, "duct fan thruster"]
    if thrust_spec:
        query_parts.append(str(thrust_spec))
    if voltage_spec:
        query_parts.append(str(voltage_spec))
    query_parts.append("datasheet specs")
    search_query = " ".join(query_parts)

    print(f"[duct_search] Searching: {search_query}")
    try:
        reqsearch = requests.post(
            f"{SERVICE_URLS['search_service']}/post_regular_search",
            json={"email": email, "project_name": project_name, "search_data": search_query},
            timeout=config.REQUEST_TIMEOUT
        ).json()
        print("[duct_search] Result ref_data:", reqsearch[email]['ref_data'])
        return reqsearch[email]['ref_data']
    except Exception as e:
        print(f"[duct_search] Primary search failed: {e} — attempting service restart")
        try:
            requests.post(
                f"{SERVICE_URLS['restart_service']}/restart_search_service",
                json={"service": "google_search_comps.service"},
                timeout=config.REQUEST_TIMEOUT
            )
            reqsearch = requests.post(
                f"{SERVICE_URLS['search_service']}/post_regular_search",
                json={"email": email, "project_name": project_name, "search_data": search_query},
                timeout=config.REQUEST_TIMEOUT
            ).json()
            print("[duct_search] Retry ref_data:", reqsearch[email].get('ref_data') or reqsearch[email].get('snippet_ref'))
            return reqsearch[email].get('ref_data') or reqsearch[email].get('snippet_ref') or []
        except Exception as e2:
            print(f"[duct_search] Service restart also failed: {e2}")
            return []

def Selection_optimizedlist(email,project_name,catego,modelfile,communication,quantity):
        print("Adding the selection optimization process") 
        payloadselection = {"email":email,"project_name":project_name,"category":catego,"modelfile":modelfile,"communication":communication,"quantity":quantity}
        reqselect = requests.post(f"{SERVICE_URLS['storage']}/optimize_part_selection",json=payloadselection).json() 
        print("Selected payload: ",reqselect) 
        return reqselect            

def actuator_communication_protocol(email,payloadcomp):
    
    reqcomps = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadcomp).json()
    print("Selected communication protocol: ",reqcomps[email])
    return reqcomps[email]
def Select_propulsion_actuator(email,project_name,typedata,extract_internal,catego,jsonoperation,listops,anatomyselect,robot_strucdescp,robottype_structure):   
                     #Getting project operation 
                     #print(list(jsonoperation))   
        selectops = list(jsonoperation)[1]
        print(jsonoperation[selectops])   
        if typedata  ==  "list":
                     for ops in jsonoperation[selectops]:
                          print("Classify robot operation: ",ops["operation_name"])
                          #Use semantic to classify the selected environment 
                          extenv = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':ops["operation_name"],'ref_data':list(listops)}}).json()
                          print("Environment selected: ",extenv['max_command']) 
                          print("Select actuator or propulsion system",ops,listops[extenv['max_command']])  #Select the actuator or propulsion system  
                          #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>..
                             # Propulsion based on the environment request on the system 
                          if extenv['max_command'] == "Aviation":
                                      print("Select the propulsion system for the Aviation mode")
                                      print("Selected environment: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      aviation_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of aviation propulsion from this list "+conv_str+" from type of robot "+anatomyselect+" and use this requirement description"+robot_strucdescp+" choose propulsion based on the mission of requirement to make it as fast and efficient or mission based infiltration for nature mimicking design answer in short answer"}).json()
                                      print("Selected Propulsion for ",aviation_type[email]) 
                                      struct_propulsion = listops[extenv['max_command']]["Propeller"]  
                                      print("struct_propulsion for Aviation ",struct_propulsion)
                                      #Select the propulsion based on the environmental on the robot mission require 
                                      Propulsion_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":catego}).json()[email]
                                      #Select the propulsion system from the list 
                                      select_propulsion = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the ducted fan from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                     
                                      selected_propulsion = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_propulsion[email],'ref_data':Propulsion_list}}).json()
                                      Propulsion_and_driver_search = selected_propulsion['max_command']
                                      print("Selected aerial_propulsion: ",Propulsion_and_driver_search)
                                      
                                      #Now select the driver for the propulsion system 
                                      select_flightcontrol = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json={"email":email,"command":"Select the flight controller from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                      selected_flightcontrol = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_flightcontrol[email],'ref_data':Propulsion_list}}).json()
                                      Flight_controller = selected_flightcontrol['max_command']
                                      print("Selected flight controller: ",Flight_controller)
                                      
                                      payload_esc = {"email":email,"command":"Select the Elctronics Speed Control from the list here "+str(Propulsion_list)+" answer in just components name selected only no explaination"} #Getting the esc from the motion system list of the compnent 
                                      select_esc_bldc_motor = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payload_esc).json() 
                                      print("Select the ESC for the motor for flying capability: ",select_esc_bldc_motor[email])
                                      
                                      # Grouping propulsion system components for Aviation
                                      propulsion_group = {
                                          "Propulsion_system": {
                                              "Aviation_propulsion": Propulsion_and_driver_search,
                                              "Flight_controller": Flight_controller,
                                              "ESC": select_esc_bldc_motor[email]
                                          }
                                      }
                                      print("Grouping Aviation Propulsion System: ", propulsion_group)
                                      
                                      thruster_q = 1
                                      if "Thruster_required" in list(robottype_structure):
                                          thruster_q = robottype_structure["Thruster_required"]
                                          
                                      # Selection_optimizedlist(email, project_name, catego, json.dumps(propulsion_group), "Multiple_components_Propulsion", thruster_q)
                                      # Storing grouped components via API
                                      requests.post(f"{SERVICE_URLS['storage']}/store_group_component", json={"email": email, "project_name": project_name, "groupcomps": propulsion_group})
                                      print("List component for Flight control: ",Flight_controller,select_esc_bldc_motor[email])

                                            
                                    
                          if extenv['max_command'] == "Aquatic":
                                      print("Select the propulsion system for the Aquatic mode") 
                                      print("Selected environment: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      aquatic_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of aquatic propulsion from this list "+conv_str+" from type of robot "+anatomyselect+" and use this requirement description"+robot_strucdescp+" choose propulsion based on the mission of requirement to make it as fast and efficient or mission based infiltration for nature mimicking design answer in short answer"}).json()
                                      print("Selected Propulsion for ",aquatic_type[email]) 
                                      struct_propulsion = listops[extenv['max_command']]["Propeller"] 
                                      print("struct_propulsion for Aquatic ",struct_propulsion)
                                      #Select the propulsion based on the environmental on the robot mission require 
                                      Propulsion_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":catego}).json()[email]
                                      #Select the propulsion system from the list 
                                      select_propulsion = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the ducted fan from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                      selected_propulsion = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,"command":select_propulsion[email],"ref_data":Propulsion_list}}).json()
                                      Propulsion_and_driver_search = selected_propulsion["max_command"]
                                      print("Selected Aquatic propulsion: ",Propulsion_and_driver_search)
                                      
                                      #Now select the driver for the propulsion system 
                                      select_flightcontrol = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json={"email":email,"command":"Select the flight controller from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                      selected_flightcontrol = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,"command":select_flightcontrol[email],"ref_data":Propulsion_list}}).json()
                                      Flight_controller = selected_flightcontrol["max_command"]
                                      print("Selected flight controller: ",Flight_controller)
                                      
                                      payload_esc = {"email":email,"command":"Select the Elctronics Speed Control from the list here "+str(Propulsion_list)+" answer in just components name selected only no explaination"} #Getting the esc from the motion system list of the compnent 
                                      select_esc_bldc_motor = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payload_esc).json() 
                                      print("Select the ESC for the motor contol for aquatic diving: ",select_esc_bldc_motor[email])
                                      
                                      # Grouping propulsion system components for Aquatic
                                      propulsion_group = {
                                          "Propulsion_system": {
                                              "Aquatic_propulsion": Propulsion_and_driver_search,
                                              "Flight_controller": Flight_controller,
                                              "ESC": select_esc_bldc_motor[email]
                                          }
                                      }
                                      print("Grouping Aquatic Propulsion System: ", propulsion_group)
                                      
                                      thruster_q = 1
                                      if "Thruster_required" in list(robottype_structure):
                                          thruster_q = robottype_structure["Thruster_required"]
                                          
                                      # Selection_optimizedlist(email, project_name, catego, json.dumps(propulsion_group), "Multiple_components_Propulsion", thruster_q)
                                      # Storing grouped components via API
                                      requests.post(f"{SERVICE_URLS['storage']}/store_group_component", json={"email": email, "project_name": project_name, "groupcomps": propulsion_group})
                                      print("List component for Flight control: ",Flight_controller,select_esc_bldc_motor[email])
                                      
                                   
                          if extenv['max_command'] == "Terrestrial":
                                      print("Select the actuator and propulsion on Terrestrial mode")  
                                      print("Selected environment: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      terrestrial_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of terrestrial from this list "+conv_str+" and type of robot is "+anatomyselect+" consider weight and power per ratio to choose actuators or terrain propulsion answer in short answer"}).json()
                                      print("Selected Actuators for ",terrestrial_type[email]) 
                                      #Select based on the robot anatomy 
                                      #Use semantic selection for each category function 
                                      #Store the leg part of robot for the terrain 
                                      print("Robot _structure analysis: ",robottype_structure)
                                      print("Proccessing robot structure leg and actuator for the leg")
                                      
                                      # Fetch available components from Motion_system
                                      motion_list_res = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                                                    json={"email":email, "project_name":project_name, "category":"Motion_system"}).json()
                                      motion_list = motion_list_res.get(email, [])
                                      
                                      # Select servo multiplexer via Gemini
                                      mux_prompt = f"From this list of components: {motion_list}, select a suitable 'Servo Multiplexer' for a robot needing multiple servo controls. Answer only with the component name. No explanation."
                                      mux_select_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json={"email":email, "command": mux_prompt}).json()
                                      mux_raw = mux_select_resp.get(email, "")
                                      matched_mux_res = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                                    json={email: {"project_name":project_name, 'command':mux_raw, 'ref_data':motion_list}}).json()
                                      selected_mux = matched_mux_res.get('max_command')
                                      
                                      if selected_mux:
                                          print("Selected Servo Multiplexer:", selected_mux)
                                          # Get joint count from anatomy
                                          total_servos = robottype_structure.get("servo_required", 0)
                                          
                                          # Get channels capacity from Gemini
                                          channels_prompt = f"How many servo channels does the component '{selected_mux}' support? Answer with a single number only."
                                          channels_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json={"email":email, "command": channels_prompt}).json()
                                          channels_raw = re.sub(r'[^0-9]', '', channels_resp.get(email, "16"))
                                          channels = int(channels_raw) if channels_raw else 16
                                          
                                          # Calculate quantity
                                          mux_quantity = math.ceil(total_servos / channels) if channels > 0 else 1
                                          print(f"Total servos: {total_servos}, Mux channels: {channels}, Required muxes: {mux_quantity}")
                                          
                                          # Get communication protocol
                                          comm_prompt = f"What is the communication protocol for the '{selected_mux}' servo multiplexer? (e.g., I2C, SPI, UART). Answer with only the protocol name."
                                          comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json={"email":email, "command": comm_prompt}).json()
                                          protocol = re.sub(r'[^A-Z0-9-]', '', comm_resp.get(email, "I2C").upper())
                                          
                                          # Store in terrain propulsion group
                                          terrestrial_group = {
                                              "terrain propulsion": {
                                                  "model": selected_mux,
                                                  "communication": protocol,
                                                  "quantity": mux_quantity,
                                                  "channels": total_servos
                                              }
                                          }
                                          requests.post(f"{SERVICE_URLS['storage']}/store_group_component", 
                                                       json={"email": email, "project_name": project_name, "groupcomps": terrestrial_group})
                                          Selection_optimizedlist(email,project_name,"Motion_system",selected_mux,"I2C",mux_quantity)
                                          print("Stored terrestrial propulsion group:", terrestrial_group)
                          #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
                             #Getting the actuator for the manipulator 
                          if extenv['max_command'] == "Manipulator": 
                                      print("Select the actuator for the manipulator")
                                      print("Selected manipulator: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      manipulator_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of manipulator from this list "+conv_str+" and type of robot is "+anatomyselect+" consider weight and torque per ratio to choose actuators answer in short answer"}).json()
                                      print("Selected Actuators for ",manipulator_type[email]) 
                                      struct_kinematic = listops[extenv['max_command']]["Robotics arm"]
                                      print("Robotics arm manipulator: ",struct_kinematic)  #getting the structure of the robotics arm 
                                      #Add more appendige into the robot anatomy
                                      print("Get robot structure: ",robot_strucdescp,robottype_structure) 
                                      #manipulator_json = json.dumps({"robot_arm":2})
                                      payloadmanipulator = {"email":email,"command":"From this description "+str(robot_strucdescp)+" count the number of robot arm require in only one digit number no explaination"}
                                      count_manipulator = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadmanipulator).json()
                                      print("Manipulator arm require: ",count_manipulator[email])
                                      joint_armmanipulator = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json={"email":email,"command":"From this description "+str(robot_strucdescp)+" get the number of joint of each arm require answer only one digitnumber no explaination"}).json()
                                      print("Joint arm require: ",joint_armmanipulator[email])
                                      #getting the gripper type data
                                      grippers_type = requests.get(f"{SERVICE_URLS['storage']}/get_roboticsgripper").json()["robotic_grippers"]
                                      #print("Robotics gripper list ",grippers_type) 
                                      payloadgripper = {"email":email,"command":"From this description "+str(robot_strucdescp)+" give me the suitable type of the gripper for the task from this list "+str(list(grippers_type))+" answer just one you selected no explaination require"}
                                      count_gripper = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadgripper).json()
                                      print("Gripper require: ",count_gripper[email])
                                      #Semantic selection from the gripper 
                                      selected_gripper = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':count_gripper[email],'ref_data':list(grippers_type)}}).json()
                                      print("Getting selected gripper: ",selected_gripper['max_command'])
                                      #Selected gripper and processing 
                                      gripper_details = grippers_type[selected_gripper['max_command']]  #Getting the gripper details 
                                      try:
                                         print("Grippers function: ",gripper_details) #getting the json file for the gripper function 
                                         print("Finger require for the gripper: ",gripper_details['fingers']) #Getting finger number
                                         print("Joint per finction of gripper: ", gripper_details['joints_per_finger']) #Getting the joint per finger  
                                      except:
                                           print("Error functioning finger gripper")

                                      print("Environment that gripper require sensors: ",gripper_details['use_cases']) #Sendin data to the Sensors category
                                      print("Calculate the number of joint and component communication")
                                      
                                      #Arm part servo and actuator 
                                      Arm_num = int(count_manipulator[email]) #Count the number of arm require 
                                      joint_eacharm = int(joint_armmanipulator[email])
                                      print("Arm part: ",Arm_num,"Joint on each arm: ",joint_eacharm)
                                      #Getting the Aarm part analysis 
                                      #Gripper part micro servo and actuator 
                                      finger_gripper = gripper_details['fingers']
                                      joint_perfinger = gripper_details['joints_per_finger'] #getting the joint per function 
                                      print("Finger part",finger_gripper,"Joint on each finger",joint_perfinger) #getting the joint per finger 
                                      #print("Robot _structure analysis: ",robottype_structure)
                                      reqstruct_manipulator = requests.get(f"{SERVICE_URLS['storage']}/robotics_manipulators").json()[anatomyselect] #Getting the structure of the robotics arm manipulator 
                                      print("Robotics structure: ",anatomyselect,reqstruct_manipulator)
                                      listcomps  = ["I2C","SPI","CAN-bus","UART"]
                                      listqualify = ["SPI","CAN-bus","UART"] #This list use the microcontroller 
                                      protocol_composelect  = {"I2C":"Servo_multiplexer","SPI":"MCUs","CAN-bus":"MCUs","UART":"MCUs"}
                                      list_components = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":"Motion_system"}).json()[email]
                                      print("List components ",list_components)
                                      #Select based on description 
                                      # Initializing grouped structure components
                                      arm_servo_selected = None
                                      arm_mcu_selected = None
                                      gripper_servo_selected = None
                                      gripper_mcu_selected = None
                                      
                                      # Arm part selection
                                      if Arm_num >=1 and joint_eacharm >=1:
                                          print("The condition of this robot has arm require")
                                          total_jointarm = Arm_num*joint_eacharm
                                          payloadgemini = {"email":email,"command":"From this description "+str(robot_strucdescp)+" select 1 servo motor from the list here "+str(list_components)+" answer just one you selected no explaination require"}
                                          select_servo_arm = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadgemini).json()
                                          select_servo_arm_semantic = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_servo_arm[email],'ref_data':list_components}}).json()
                                          arm_servo_selected = select_servo_arm_semantic['max_command']
                                          
                                          print("Select the MCU for the robotic arm (UART for system comm): ")
                                          mcus_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":"Microcontroller"}).json()[email]
                                          payloadmcus = {"email":email,"command":"Select just one stm32 microcontroller to control the robotic arm from the list "+str(mcus_list)+" answer in just the name from the list"}
                                          selectmcus_arm = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadmcus).json()
                                          semantic_mcus_arm = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':selectmcus_arm[email],'ref_data':mcus_list}}).json()
                                          arm_mcu_selected = semantic_mcus_arm['max_command']
                                          
                                      # Gripper part selection
                                      if isinstance(finger_gripper, int) and isinstance(joint_perfinger, int) and finger_gripper >= 1 and joint_perfinger >= 1: 
                                          print("Create finger and finger joint for gripper or hand of robot")
                                          payloadgemini_gripper = {"email":email,"command":"From this description "+str(robot_strucdescp)+" select 1 micro servo motor for small gripper from the list here "+str(list_components)+" answer just one you selected no explaination require"}
                                          select_servo_gripper = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadgemini_gripper).json()
                                          try:
                                            select_servo_gripper_semantic = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{'command':select_servo_gripper[email],'ref_data':list_components}}).json()
                                            gripper_servo_selected = select_servo_gripper_semantic['max_command']
                                          except:
                                              print("Error select the gripper servo motor ")  
                                          print("Select the MCU for the robotic gripper (UART for system comm): ")
                                          mcus_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":"Microcontroller"}).json()[email]
                                          payloadmcus_gripper = {"email":email,"command":"Select just one stm32 microcontroller to control the robotic gripper from the list "+str(mcus_list)+" answer in just the name from the list"}
                                          selectmcus_gripper = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadmcus_gripper).json()
                                          try:
                                             semantic_mcus_gripper = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':selectmcus_gripper[email],'ref_data':mcus_list}}).json()
                                             gripper_mcu_selected = semantic_mcus_gripper['max_command']
                                          except:
                                             print("Error select the gripper MCU")

                                      # Grouping Manipulator System
                                      manipulator_group = {
                                          "Manipulator_system": {
                                              "Arms": {
                                                  "Servo": arm_servo_selected,
                                                  "MCU": arm_mcu_selected,
                                                  "Protocol_Servo": "PWM",
                                                  "Protocol_Main": "UART",
                                                  "Count": Arm_num,
                                                  "Joints": joint_eacharm
                                              },
                                              "Gripper": {
                                                  "Servo": gripper_servo_selected,
                                                  "MCU": gripper_mcu_selected,
                                                  "Protocol_Servo": "PWM",
                                                  "Protocol_Main": "UART",
                                                  "Fingers": finger_gripper,
                                                  "Joints": joint_perfinger
                                              }
                                          }
                                      }
                                      print("Grouping Manipulator System: ", manipulator_group)
                                      # Selection_optimizedlist(email, project_name, catego, json.dumps(manipulator_group), "Multiple_components_Manipulator", 1)
                                      # Storing grouped components via API
                                      requests.post(f"{SERVICE_URLS['storage']}/store_group_component", json={"email": email, "project_name": project_name, "groupcomps": manipulator_group})
                                      #Checking the structure if the the robot in case the robot consist of arm in the structure use the structure from the json file format 
                                      if reqstruct_manipulator['arm_count'] != 0:
                                                     print("Checking if in case the robotic arm in structure is not equal 0 then select one ") 
                                      

        if typedata  ==  "dict":
                         
                     for ops in jsonoperation[selectops]:
                          print("Classify robot operation: ",ops["operation_name"])
                          #Use semantic to classify the selected environment 
                          extenv = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':ops["operation_name"],'ref_data':list(listops)}}).json()
                          print("Environment selected: ",extenv['max_command']) 
                          print("Select actuator or propulsion system",ops,listops[extenv['max_command']])  #Select the actuator or propulsion system  
                          #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>..
                             # Propulsion based on the environment request on the system 
                          if extenv['max_command'] == "Aviation":
                                      print("Select the propulsion system for the Aviation mode")
                                      print("Selected environment: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      aviation_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of aviation propulsion from this list "+conv_str+" from type of robot "+anatomyselect+" and use this requirement description"+robot_strucdescp+" choose propulsion based on the mission of requirement to make it as fast and efficient or mission based infiltration for nature mimicking design answer in short answer"}).json()
                                      print("Selected Propulsion for ",aviation_type[email]) 
                                      struct_propulsion = listops[extenv['max_command']]["Propeller"]  
                                      print("struct_propulsion for Aviation ",struct_propulsion)
                                      #Select the propulsion based on the environmental on the robot mission require 
                                      Propulsion_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":catego}).json()[email]
                                      #Select the propulsion system from the list 
                                      select_propulsion = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the ducted fan from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                     
                                      selected_propulsion = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_propulsion[email],'ref_data':Propulsion_list}}).json()
                                      Propulsion_and_driver_search = selected_propulsion['max_command']
                                      print("Selected aerial_propulsion: ",Propulsion_and_driver_search)
                                      #Now select the driver for the propulsion system 
                                      select_flightcontrol = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json={"email":email,"command":"Select the flight controller from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                      selected_flightcontrol = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_flightcontrol[email],'ref_data':Propulsion_list}}).json()
                                      Flight_controller = selected_flightcontrol['max_command']
                                      print("Selected flight controller: ",Flight_controller)
                                      payload_esc = {"email":email,"command":"Select the Elctronics Speed Control from the list here "+str(Propulsion_list)+" answer in just components name selected only no explaination"} #Getting the esc from the motion system list of the compnent 
                                      select_esc_bldc_motor = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payload_esc).json() 
                                      print("Select the ESC for the motor for flying capability: ",select_esc_bldc_motor[email])
                                      print("List component for Flight control: ",Flight_controller,select_esc_bldc_motor[email])

                                      # Grouping propulsion system components for Aviation (dict mode)
                                      propulsion_group = {
                                          "Propulsion_system": {
                                              "Aviation_propulsion": Propulsion_and_driver_search,
                                              "Flight_controller": Flight_controller,
                                              "ESC": select_esc_bldc_motor[email]
                                          }
                                      }
                                      print("Grouping Aviation Propulsion System (dict): ", propulsion_group)

                                      thruster_q = 1
                                      if "Thruster_required" in list(robottype_structure):
                                          thruster_q = robottype_structure["Thruster_required"]

                                      # Selection_optimizedlist(email, project_name, catego, json.dumps(propulsion_group), "Multiple_components_Propulsion", thruster_q)
                                      # Storing grouped components via API
                                      requests.post(f"{SERVICE_URLS['storage']}/store_group_component", json={"email": email, "project_name": project_name, "groupcomps": propulsion_group})
                                            
                                    
                          if extenv['max_command'] == "Aquatic":
                                      print("Select the propulsion system for the Aquatic mode") 
                                      print("Selected environment: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      aquatic_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of aquatic propulsion from this list "+conv_str+" from type of robot "+anatomyselect+" and use this requirement description"+robot_strucdescp+" choose propulsion based on the mission of requirement to make it as fast and efficient or mission based infiltration for nature mimicking design answer in short answer"}).json()
                                      print("Selected Propulsion for ",aquatic_type[email]) 
                                      struct_propulsion = listops[extenv['max_command']]["Propeller"] 
                                      print("struct_propulsion for Aquatic ",struct_propulsion)
                                      #Select the propulsion based on the environmental on the robot mission require 
                                      Propulsion_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":catego}).json()[email]
                                      #Select the propulsion system from the list 
                                      select_propulsion = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the ducted fan from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                      selected_propulsion = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_propulsion[email],'ref_data':Propulsion_list}}).json()
                                      Propulsion_and_driver_search = selected_propulsion['max_command']
                                      print("Selected Aquatic propulsion: ",Propulsion_and_driver_search)
                                      #Now select the driver for the propulsion system 
                                      select_flightcontrol = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json={"email":email,"command":"Select the flight controller from the list "+str(Propulsion_list)+" answer in just components name selected only no explaination"}).json()
                                      selected_flightcontrol = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_flightcontrol[email],'ref_data':Propulsion_list}}).json()
                                      Flight_controller = selected_flightcontrol['max_command']
                                      print("Selected flight controller: ",Flight_controller)
                                      payload_esc = {"email":email,"command":"Select the Elctronics Speed Control from the list here "+str(Propulsion_list)+" answer in just components name selected only no explaination"} #Getting the esc from the motion system list of the compnent 
                                      select_esc_bldc_motor = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payload_esc).json() 
                                      print("Select the ESC for the motor contol for aquatic diving: ",select_esc_bldc_motor[email])
                                      #Store the data of the selected component with  communication and quantity require for the component 
                                      print("List component for Flight control: ",Flight_controller,select_esc_bldc_motor[email])

                                      # Grouping propulsion system components for Aquatic (dict mode)
                                      propulsion_group = {
                                          "Propulsion_system": {
                                              "Aquatic_propulsion": Propulsion_and_driver_search,
                                              "Flight_controller": Flight_controller,
                                              "ESC": select_esc_bldc_motor[email]
                                          }
                                      }
                                      print("Grouping Aquatic Propulsion System (dict): ", propulsion_group)

                                      thruster_q = 1
                                      if "Thruster_required" in list(robottype_structure):
                                          thruster_q = robottype_structure["Thruster_required"]

                                      # Selection_optimizedlist(email, project_name, catego, json.dumps(propulsion_group), "Multiple_components_Propulsion", thruster_q)
                                      # Storing grouped components via API
                                      requests.post(f"{SERVICE_URLS['storage']}/store_group_component", json={"email": email, "project_name": project_name, "groupcomps": propulsion_group})
                                      #Selection_optimizedlist(email,project_name,catego,Propulsion_and_driver_search,"PWM_to_driver",th_q)
                                      
                                   
                          if extenv['max_command'] == "Terrestrial":
                                      print("Select the actuator and propulsion on Terrestrial mode")  
                                      print("Selected environment: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      terrestrial_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of terrestrial from this list "+conv_str+" and type of robot is "+anatomyselect+" consider weight and power per ratio to choose actuators or terrain propulsion answer in short answer"}).json()
                                      print("Selected Actuators for ",terrestrial_type[email]) 
                                      #Select based on the robot anatomy 
                                      #Use semantic selection for each category function 
                                      print("Robot _structure analysis: ",robottype_structure)

                                      # Fetch available components from Motion_system (dict mode)
                                      motion_list_res = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir", 
                                                                    json={"email":email, "project_name":project_name, "category":"Motion_system"}).json()
                                      motion_list = motion_list_res.get(email, [])
                                      # Select servo multiplexer via Gemini
                                      mux_prompt = f"From this list of components: {motion_list}, select a suitable 'Servo Multiplexer' for a robot needing multiple servo controls. Answer only with the component name. No explanation."
                                      mux_select_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json={"email":email, "command": mux_prompt}).json()
                                      mux_raw = mux_select_resp.get(email, "")
                                      matched_mux_res = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match", 
                                                                    json={email: {"project_name":project_name, 'command':mux_raw, 'ref_data':motion_list}}).json()
                                      selected_mux = matched_mux_res.get('max_command')
                                      
                                      if selected_mux:
                                          print("Selected Servo Multiplexer (dict):", selected_mux)
                                          # Get joint count from anatomy
                                          total_servos = robottype_structure.get("servo_required", 0)
                                          
                                          # Get channels capacity from Gemini
                                          channels_prompt = f"How many servo channels does the component '{selected_mux}' support? Answer with a single number only."
                                          channels_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json={"email":email, "command": channels_prompt}).json()
                                          channels_raw = re.sub(r'[^0-9]', '', channels_resp.get(email, "16"))
                                          channels = int(channels_raw) if channels_raw else 16
                                          
                                          # Calculate quantity
                                          mux_quantity = math.ceil(total_servos / channels) if channels > 0 else 1
                                          print(f"Total servos: {total_servos}, Mux channels: {channels}, Required muxes: {mux_quantity}")
                                          
                                          # Get communication protocol
                                          comm_prompt = f"What is the communication protocol for the '{selected_mux}' servo multiplexer? (e.g., I2C, SPI, UART). Answer with only the protocol name."
                                          comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json={"email":email, "command": comm_prompt}).json()
                                          protocol = re.sub(r'[^A-Z0-9-]', '', comm_resp.get(email, "I2C").upper())
                                          
                                          # Store in terrain propulsion group
                                          terrestrial_group = {
                                              "terrain propulsion": {
                                                  "model": selected_mux,
                                                  "communication": protocol,
                                                  "quantity": mux_quantity,
                                                  "total_servos_supported": total_servos
                                              }
                                          }
                                          requests.post(f"{SERVICE_URLS['storage']}/store_group_component", 
                                                       json={"email": email, "project_name": project_name, "groupcomps": terrestrial_group})
                                          print("Stored terrestrial propulsion group (dict):", terrestrial_group)
                                   
                          #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
                             #Getting the actuator for the manipulator 
                          if extenv['max_command'] == "Manipulator": 
                                      print("Select the actuator for the manipulator")
                                      print("Selected manipulator: ",listops[extenv['max_command']])
                                      conv_str = str(list(listops[extenv['max_command']]))
                                      print(conv_str,type(conv_str))
                                      manipulator_type = requests.post(f"{SERVICE_URLS['llm_helper']}/nemotron_chat",json={"email":email,"command":"Select the type of manipulator from this list "+conv_str+" and type of robot is "+anatomyselect+" consider weight and torque per ratio to choose actuators answer in short answer"}).json()
                                      print("Selected Actuators for ",manipulator_type[email]) 
                                      struct_kinematic = listops[extenv['max_command']]["Robotics arm"]
                                      print("Robotics arm manipulator: ",struct_kinematic)  #getting the structure of the robotics arm 
                                      #Add more appendige into the robot anatomy
                                      #reading the robot description data 
                                      print("Get robot structure: ",robot_strucdescp)  
                                      payloadmanipulator = {"email":email,"command":"From this description "+str(robot_strucdescp)+" count the number of robot arm require in digit number no explaination"}
                                      count_manipulator = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadmanipulator).json()
                                      #print("Manipulator arm require: ",count_manipulator[email])
                                      joint_armmanipulator = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json={"email":email,"command":"From this description "+str(robot_strucdescp)+" count the number of joint of each arm require in digit number no explaination"}).json()
                                      #print("Joint arm require: ",joint_armmanipulator[email])
                                      #getting the gripper type data
                                      grippers_type = requests.get(f"{SERVICE_URLS['storage']}/get_roboticsgripper").json()["robotic_grippers"]
                                      print("Robotics gripper list ",grippers_type)
                                      payloadgripper = {"email":email,"command":"From this description "+str(robot_strucdescp)+" give me the suitable type of the gripper for the task from this list "+str(list(grippers_type))+" answer just one you selected no explaination require"}
                                      count_gripper = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadgripper).json()
                                      #print("Gripper require: ",count_gripper[email])
                                      #Semantic selection from the gripper 
                                      selected_gripper = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':count_gripper[email],'ref_data':list(grippers_type)}}).json()
                                      print("Getting selected gripper: ",selected_gripper)
                                      gripper_details = grippers_type[selected_gripper['max_command']]  #Getting the gripper details 
                                      #print("Grippers function: ",gripper_details) #getting the json file for the gripper function 
                                      #print("Finger require for the gripper: ",gripper_details['fingers']) #Getting finger number 
                                      print("Environment that gripper require sensors: ",gripper_details['use_cases']) #Sendin data to the Sensors category 
                                      print("Calculate the number of joint and component communication")
                                      #Arm part servo and actuator 
                                      Arm_num = int(count_manipulator[email]) #Count the number of arm require 
                                      joint_eacharm = int(joint_armmanipulator[email])
                                      print("Arm part: ",Arm_num,"Joint on each arm: ",joint_eacharm)
                                      #Getting the Aarm part analysis 
                                      #Gripper part micro servo and actuator 
                                      finger_gripper = gripper_details['fingers']
                                      joint_perfinger = gripper_details['joints_per_finger'] #getting the joint per function 
                                      print("Finger part",finger_gripper,"Joint on each finger",joint_perfinger) #getting the joint per finger 
                                      reqstruct_manipulator = requests.get(f"{SERVICE_URLS['storage']}/robotics_manipulators").json()[anatomyselect] #Getting the structure of the robotics arm manipulator 
                                      print("Robotics structure: ",anatomyselect,reqstruct_manipulator)

                                      listcomps  = ["I2C","SPI","CAN-bus","UART"]
                                      listqualify = ["SPI","CAN-bus","UART"] #This list use the microcontroller 
                                      protcol_composelect  = {"I2C":"Servo_multiplexer","SPI":"Mcus","CAN-bus":"Mcus","UART":"Mcus"}
                                      list_components = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":"Motion_system"}).json()[email]
                                      print("List components ",list_components)
                                      #Select based on description 
                                      # Initializing grouped structure components
                                      arm_servo_selected = None
                                      arm_mcu_selected = None
                                      gripper_servo_selected = None
                                      gripper_mcu_selected = None
                                      
                                      # Arm part selection
                                      if Arm_num >=1 and joint_eacharm >=1:
                                          print("The condition of this robot has arm require")
                                          total_jointarm = Arm_num*joint_eacharm
                                          payloadgemini = {"email":email,"command":"From this description "+str(robot_strucdescp)+" select 1 servo motor from the list here "+str(list_components)+" answer just one you selected no explaination require"}
                                          select_servo_arm = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadgemini).json()
                                          select_servo_arm_semantic = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':select_servo_arm[email],'ref_data':list_components}}).json()
                                          arm_servo_selected = select_servo_arm_semantic['max_command']
                                          
                                          print("Select the MCU for the robotic arm (UART for system comm): ")
                                          mcus_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":"Microcontroller"}).json()
                                          payloadmcus = {"email":email,"command":"Select just one stm32 microcontroller to control the robotic arm from the list "+str(mcus_list)+" answer in just the name from the list"}
                                          selectmcus_arm = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadmcus).json()
                                          semantic_mcus_arm = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':selectmcus_arm[email],'ref_data':mcus_list}}).json()
                                          arm_mcu_selected = semantic_mcus_arm['max_command']
                                          
                                      # Gripper part selection
                                      if isinstance(finger_gripper, int) and isinstance(joint_perfinger, int) and finger_gripper >= 1 and joint_perfinger >= 1: 
                                          print("Create finger and finger joint for gripper or hand of robot")
                                          payloadgemini_gripper = {"email":email,"command":"From this description "+str(robot_strucdescp)+" select 1 micro servo motor for small gripper from the list here "+str(list_components)+" answer just one you selected no explaination require"}
                                          select_servo_gripper = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadgemini_gripper).json()
                                          select_servo_gripper_semantic = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{'command':select_servo_gripper[email],'ref_data':list_components}}).json()
                                          gripper_servo_selected = select_servo_gripper_semantic['max_command']
                                          
                                          print("Select the MCU for the robotic gripper (UART for system comm): ")
                                          mcus_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":"Microcontroller"}).json()
                                          payloadmcus_gripper = {"email":email,"command":"Select just one stm32 microcontroller to control the robotic gripper from the list "+str(mcus_list)+" answer in just the name from the list"}
                                          selectmcus_gripper = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadmcus_gripper).json()
                                          semantic_mcus_gripper = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':selectmcus_gripper[email],'ref_data':mcus_list}}).json()
                                          gripper_mcu_selected = semantic_mcus_gripper['max_command']

                                      # Grouping Manipulator System
                                      manipulator_group = {
                                          "Manipulator_system": {
                                              "Arms": {
                                                  "Servo": arm_servo_selected,
                                                  "MCU": arm_mcu_selected,
                                                  "Protocol_Servo": "PWM",
                                                  "Protocol_Main": "UART",
                                                  "Count": Arm_num,
                                                  "Joints": joint_eacharm
                                              },
                                              "Gripper": {
                                                  "Servo": gripper_servo_selected,
                                                  "MCU": gripper_mcu_selected,
                                                  "Protocol_Servo": "PWM",
                                                  "Protocol_Main": "UART",
                                                  "Fingers": finger_gripper,
                                                  "Joints": joint_perfinger
                                              }
                                          }
                                      }
                                      print("Grouping Manipulator System: ", manipulator_group)
                                      # Selection_optimizedlist(email, project_name, catego, json.dumps(manipulator_group), "Multiple_components_Manipulator", 1)
                                      # Storing grouped components via API
                                      requests.post(f"{SERVICE_URLS['storage']}/store_group_component", json={"email": email, "project_name": project_name, "groupcomps": manipulator_group})
                                                        
                                      #Checking the structure if the the robot in case the robot consist of arm in the structure use the structure from the json file format 
                                      if reqstruct_manipulator['arm_count'] != 0:
                                                     print("Checking if in case the robotic arm in structure is not equal 0 then select one ") 
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>                
        #Select the microcontroller 
async def Microcontroller_selection(mcus_selectpayload):
         email = mcus_selectpayload.get("email") #getting the email data to select the project component selected from previously 
         project_name = mcus_selectpayload.get("project_name") #getting the project name 
         requirement = mcus_selectpayload.get("requirement") #getting the requirement data   
         selected_component  = requests.get(f"{SERVICE_URLS['storage']}/get_optimize_select").json()[email][project_name] #Post request the mircrocontroller          
         print("Select Loop the component selection ",selected_component) #Getting the the component selected   
         
         # Detect and count communication protocols
         target_protocols = ["I2C", "CAN-bus", "UART", "SPI"]
         protocol_counts = {p: 0 for p in target_protocols}
         multiplexer_mcudev_req = {}

         for category, components in selected_component.items():
             if isinstance(components, dict):
                 for comp_name, comp_data in components.items():
                     comm = comp_data.get("communication", "")
                     
                     # If communication is missing or N/A, try to find it via Gemini
                     if not comm or comm == "N/A":
                         print(f"Communication for {comp_name} is missing/N/A. Searching via Gemini...")
                         payload_comm = {
                             "email": email,
                             "command": f"What is the communication protocol for the component '{comp_name}'? (e.g., I2C, SPI, UART, CAN). Answer with only the protocol name. If unknown, answer 'N/A'."
                         }
                         try:
                             gemini_comm_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json=payload_comm).json()
                             comm = gemini_comm_resp.get(email, "N/A")
                             # Clean up protocol name from Gemini
                             if comm:
                                 # Basic cleaning: uppercase and remove punctuation
                                 comm = re.sub(r'[^A-Z0-9-]', '', comm.upper())
                                 if "NOTFOUND" in comm or "UNKNOWN" in comm:
                                     comm = "N/A"
                             else:
                                 comm = "N/A"
                                 
                             # Update component data so it's used in mapping later
                             comp_data["communication"] = comm
                             print(f"Gemini identified protocol for {comp_name}: {comm}")
                         except Exception as e:
                             print(f"Error querying Gemini for protocol of {comp_name}: {e}")
                             comm = "N/A"

                     qty = comp_data.get("Quantity", comp_data.get("quantity", 1))
                     if not isinstance(qty, (int, float)):
                         try:
                             qty = int(qty)
                         except:
                             qty = 1
                     else:
                         qty = int(qty)
                     
                     if (("I2C" in comm) or ("UART" in comm)) and qty > 1:
                         mux_msg = "I2C multiplexer" if "I2C" in comm else "UART multiplexer"
                         multiplexer_mcudev_req[comp_name] = f"This component model in group component to connect with the {mux_msg}, or MCUs to connect with the sub component device"

                     # Robust protocol matching and counting
                     norm_comm = comm.upper()
                     for p in target_protocols:
                         p_val = p.upper()
                         # Match if p is in comm (e.g., "I2C" in "I2C-1") or if base protocol matches (e.g., "CAN" in "CAN-BUS")
                         if p_val in norm_comm or (p_val.split("-")[0] in norm_comm and len(p_val.split("-")[0]) > 2):
                             # I2C and CAN-bus are shared buses: count once per component model group
                             if p == "I2C" or p == "CAN-bus":
                                 protocol_counts[p] += 1
                             # UART and SPI often require unique resources/lines: count qty
                             else:
                                 protocol_counts[p] += qty

         print("Detected Protocol Counts: ", protocol_counts)
         print("Multiplexer/MCU Requirements: ", multiplexer_mcudev_req)
         
         
         allstm= requests.get(f"{SERVICE_URLS['mcu_db']}/all_mcusdb").json()
         
         print("Select the microcontroller from the mcus database: ")
         print("mcus selection from the list ")
         mcus_list = requests.post(f"{SERVICE_URLS['component_extract']}/extract_components_dir",json={"email":email,"project_name":project_name,"category":"Microcontroller"}).json()
         #print("mcus list: ",mcus_list)
         payloadmcus = {"email":email,"command":"Select the just only one stm32 microcontroller from the list "+str(mcus_list)+" answer in just the name of the microcontroller from the list"}
         selectmcus = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini",json=payloadmcus).json()
         print("Selected the microcontroller: ",selectmcus[email]) 

         try:
            semantic_mcus = requests.post(f"{SERVICE_URLS['semantic_match']}/processing_part_match",json={email:{"project_name":project_name,'command':selectmcus[email],'ref_data':allstm}}).json()
            print("Getting the mcus model: ",semantic_mcus['max_command']) 
            mcusautoselect = requests.post(f"{SERVICE_URLS['mcu_db']}/mcus_dbpath",json={"email":email,"project_name":project_name,"mcusdata":semantic_mcus['max_command']}).json()
            #print("Selected micontroller structure: ",mcusautoselect[email])   
            
            mcus_name = list(mcusautoselect[email][project_name])[0]
            print("Getting the mcus name: ",mcus_name)
            mcus_struct = mcusautoselect[email][project_name][mcus_name]
            innername = list(mcus_struct)[0]
            packagename = list(mcus_struct[innername])[0]

            global gpio_protocolmap
            gpio_protocolmap = {} # Clear for new MCU
            communication_mcus_protocol(mcus_struct,innername,packagename)
            print("communication protocol: ",gpio_protocolmap)

            # Select and map pins for required protocols
            selected_protocol_pins = {}
            for protocol, count in protocol_counts.items():
                if count > 0:
                    protocol_key = protocol.split("-")[0].upper() # CAN-bus -> CAN
                    available = gpio_protocolmap.get(protocol_key, {})
                    selected_protocol_pins[protocol] = {}
                    
                    # Sort instances to be deterministic
                    instances = sorted(available.keys())
                    assigned_instances = instances[:count]
                    
                    for inst in assigned_instances:
                        selected_protocol_pins[protocol][inst] = available[inst]
            
            print("Selected Protocol Pins Storage: ", selected_protocol_pins)
            
            # Semantic Battery Detection
            all_comp_names = []
            for category, components in selected_component.items():
                if isinstance(components, dict):
                    all_comp_names.extend(list(components.keys()))
            
            detected_batteries = []
            if all_comp_names:
                try:
                    battery_prompt = {
                        "email": email,
                        "command": f"From the following list of component names: {str(all_comp_names)}, identify which ones are batteries or power cells. Return only a Python list of the names that are batteries, example: ['battery1.glb', 'powercell.gltf']. If none are batteries, return []."
                    }
                    gemini_battery_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json=battery_prompt).json()
                    battery_list_str = gemini_battery_resp.get(email, "[]")
                    # Extract list from potential markdown or text wrapper
                    match = re.search(r"\[.*\]", battery_list_str, re.DOTALL)
                    if match:
                        detected_batteries = eval(match.group(0))
                except Exception as e:
                    print(f"Error in semantic battery detection: {e}")
            
            print("Detected Batteries for exclusion: ", detected_batteries)

            # Build requested nested structure: {email: {project: {mcu: {category: {component: {protocol: {pins}}}}}}}
            nested_mapping = {email: {project_name: {mcus_name: {}}}}
            mcu_mapping = nested_mapping[email][project_name][mcus_name]
            assignment_counters = {p: 0 for p in target_protocols}
            
            for category, components in selected_component.items():
                if isinstance(components, dict):
                    # Ensure category exists in the mapping
                    if category not in mcu_mapping:
                        mcu_mapping[category] = {}
                    
                    for comp_name, comp_data in components.items():
                        # Exclude batteries detected semantically
                        if comp_name in detected_batteries:
                            print(f"Excluding battery component: {comp_name}")
                            continue

                        comm = comp_data.get("communication", "")
                        found_comm = False
                        norm_comm = comm.upper()
                        for p in target_protocols:
                            p_val = p.upper()
                            if p_val in norm_comm or (p_val.split("-")[0] in norm_comm and len(p_val.split("-")[0]) > 2):
                                assigned_instances = list(selected_protocol_pins.get(p, {}).keys())
                                if assigned_instances:
                                    idx = assignment_counters[p]
                                    if idx < len(assigned_instances):
                                        inst = assigned_instances[idx]
                                        mcu_mapping[category][comp_name] = {
                                            p: selected_protocol_pins[p][inst]
                                        }
                                        assignment_counters[p] += 1
                                        found_comm = True
                        
                        if not found_comm:
                            # Handle N/A components or components without targeted protocols
                            protocol_msg = comm if comm else "N/A"
                            mcu_mapping[category][comp_name] = {
                                protocol_msg: {"Error": "No available channels for UNKNOWN"}
                            }
            print("Nested Component Mapping: ", nested_mapping) 
            requests.post(f"{SERVICE_URLS['storage']}/store_gpio_protocolmap",json={"email":email,"project_name":project_name,"gpio_protocolmap":nested_mapping[email][project_name]}).json() 
            return {
                "protocol_counts": protocol_counts, 
                "multiplexer_req": multiplexer_mcudev_req, 
                "pin_selection": selected_protocol_pins,
                "nested_mapping": nested_mapping
            }

         except Exception as e:
            print(f"Error selecting MCU or mapping pins: {e}")
            return {"error": str(e)}
#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
   #Select the software for the component control on each system selected by the agentic AI planning selection 
async def Software_selection(softwaredata):
         email = softwaredata.get('email') #getting the email data 
         project_name = softwaredata.get('project_name') #getting the project_name 
         robot_strucdescp = softwaredata.get('requirement') 
         print("Select software for the robot description", robot_strucdescp)
         
         try:
            # Fetch already selected components for granular mapping
            get_selected_resp = requests.get(f"{SERVICE_URLS['storage']}/get_optimize_select").json()
            selected_comp_data = get_selected_resp.get(email, {}).get(project_name, {})
            
            prompt = (
                f"Based on this robot description: '{robot_strucdescp}' AND the following selected components: {json.dumps(selected_comp_data)}, "
                "identify the necessary software functions/modules and map them to the specific components they control or interact with. "
                "Return the result ONLY as a JSON object where keys are software module names and values are objects mapping component names to their specific software-defined purpose. "
                "Example: {\"PID Control\": {\"Servo_Motor_A\": \"Position control loop\", \"Servo_Motor_B\": \"Velocity control loop\"}, \"SLAM\": {\"Lidar_Sensor\": \"Environment mapping\"}}. "
                "If no specific software is needed, return {}."
            )
            
            gemini_resp = requests.post(f"{SERVICE_URLS['gemini']}/ask_gemini", json={"email": email, "command": prompt}).json()
            software_text = gemini_resp.get(email, "{}")
            
            # Clean up the response to ensure it's valid JSON
            software_text_match = re.search(r'\{.*\}', software_text, re.DOTALL)
            if software_text_match:
                software_mapping = json.loads(software_text_match.group())
            else:
                software_mapping = {}
                
            print(f"Gemini selected software mapping: {software_mapping}")
            
            # Push each software mapping to selection_optimized using software_func as the category
            results = []
            for softw_func, mapping in software_mapping.items():
                if isinstance(mapping, dict):
                    for comp_name, purpose in mapping.items():
                        # Use softw_func as the category, comp_name as the modelfile
                        res = Selection_optimizedlist(email, project_name,"Sofware", json.dumps({softw_func:comp_name}), "N/A", 1)
                        results.append(res)
                else:
                    # Fallback if Gemini doesn't return a dict for mapping
                    res = Selection_optimizedlist(email, project_name, softw_func, "N/A", "N/A", 1)
                    results.append(res)
                
            return {"software_mapping": software_mapping, "results": results}
         except Exception as e:
            print(f"Error requesting the software selection: {e}")
            return {"error": str(e)}
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
        #URDF based stucture generate from the structure of robot joint from dynamic input of robot type to create the parameters to write the striucture for the robot 
# ------------------------------------------------
# Utility
# ------------------------------------------------

def prettify_xml(elem):
    rough = ET.tostring(elem, 'utf-8')
    reparsed = minidom.parseString(rough)
    return reparsed.toprettyxml(indent="  ")


# ------------------------------------------------
# Mesh-aware Link Creator
# ------------------------------------------------

def create_link(name, mesh_dir="meshes", mesh_ext="stl"):

    link = ET.Element("link", name=name)

    # ---------------- Inertial ----------------
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value="1.0")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(
        inertial,
        "inertia",
        ixx="0.01", ixy="0", ixz="0",
        iyy="0.01", iyz="0",
        izz="0.01"
    )
    # ---------------- Visual ----------------
    visual = ET.SubElement(link, "visual")
    ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
    geometry = ET.SubElement(visual, "geometry")

    mesh_filename = os.path.join(mesh_dir, f"{name}.{mesh_ext}")
    ET.SubElement(geometry, "mesh", filename=mesh_filename, scale="1 1 1")

    # ---------------- Collision ----------------
    collision = ET.SubElement(link, "collision")
    ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
    col_geometry = ET.SubElement(collision, "geometry")
    ET.SubElement(col_geometry, "mesh", filename=mesh_filename, scale="1 1 1")

    return link


# ------------------------------------------------
# Joint Creator
# ------------------------------------------------

def create_joint(name, parent, child, joint_type="revolute", axis="0 0 1"):

    joint = ET.Element("joint", name=name, type=joint_type)

    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    ET.SubElement(joint, "origin", xyz="0 0 0.05", rpy="0 0 0")

    if joint_type != "fixed":
        ET.SubElement(joint, "axis", xyz=axis)
        ET.SubElement(
            joint,
            "limit",
            lower="-3.14",
            upper="3.14",
            effort="50",
            velocity="5.0"
        )

    return joint


# ------------------------------------------------
# Axis inference
# ------------------------------------------------

def infer_axis(joint_name):
    if "Yaw" in joint_name or "Rotation" in joint_name:
        return "0 0 1"
    elif "Pitch" in joint_name or "Flexion" in joint_name:
        return "0 1 0"
    elif "Roll" in joint_name:
        return "1 0 0"
    else:
        return "0 0 1"


def map_joint_type(joint_type_str):
    if joint_type_str == "R":
        return "revolute"
    elif joint_type_str == "Continuous_Rotation":
        return "continuous"
    elif joint_type_str == "Continuum":
        return "fixed"
    else:
        return "revolute"


# ------------------------------------------------
# Recursive Processor
# ------------------------------------------------

def process_structure(robot_xml,
                      parent_link,
                      structure_dict,
                      mesh_dir,
                      mesh_ext,
                      prefix=""):

    for name, content in structure_dict.items():

        current_name = f"{prefix}_{name}" if prefix else name

        # Direct joint
        if isinstance(content, dict) and "type" in content:

            joint_type = map_joint_type(content["type"])
            axis = infer_axis(name)

            link_name = f"{current_name}_link"
            joint_name = f"{current_name}_joint"

            robot_xml.append(create_link(link_name, mesh_dir, mesh_ext))
            robot_xml.append(
                create_joint(joint_name, parent_link, link_name, joint_type, axis)
            )

        # Group node
        elif isinstance(content, dict):

            group_link_name = f"{current_name}_group_link"
            group_joint_name = f"{current_name}_group_joint"

            robot_xml.append(create_link(group_link_name, mesh_dir, mesh_ext))
            robot_xml.append(
                create_joint(group_joint_name,
                             parent_link,
                             group_link_name,
                             joint_type="fixed")
            )

            process_structure(
                robot_xml,
                group_link_name,
                content,
                mesh_dir,
                mesh_ext,
                prefix=current_name
            )


# ------------------------------------------------
# MAIN GENERATOR
# ------------------------------------------------

def generate_urdf(robot_name,
                  robot_data,
                  mesh_dir="meshes",
                  mesh_ext="stl"):

    robot = ET.Element("robot", name=robot_name.replace(" ", "_"))

    robot.append(create_link("base_link", mesh_dir, mesh_ext))

    joint_structure = robot_data.get("joint_structure", {})

    if joint_structure:
        process_structure(robot,
                          "base_link",
                          joint_structure,
                          mesh_dir,
                          mesh_ext)

    return prettify_xml(robot)

 
async def generaterobot_structure(path_generative_model,robot_data,project_name):
       #Generated the generative model 
       urdf_string = generate_urdf(project_name,robot_data,mesh_dir=path_generative_model,mesh_ext="stl")
       print(urdf_string)
       return urdf_string  #Return the URDF string for the generated output string data 
         


@app.post("/Generate_motion_comp_node")  
async def generate_motioncomponentsnode(request: GenerateMotionNodeRequest):
  try:
      email = request.email
      project_name = request.project_name
      requirement = request.requirement
      
      logger.info(f"Generating motion node for {email}/{project_name}")
      
      lock = get_project_lock(email, project_name)
      async with lock:
          motion_data = {"email":email,"project_name":project_name,"requirement":requirement}
          await run_async_chain_in_worker(Environmental_requirement_design, motion_data)
          
          try:
              response = request_with_retry('get', f"{SERVICE_URLS['storage']}/get_optimize_select")
              response.raise_for_status()
              reqmotstore = response.json()[email][project_name]["Motion_system"]
              logger.info(f"Successfully generated motion node for {email}/{project_name}")
              return reqmotstore
          except requests.HTTPError as e:
              logger.error(f"Failed to fetch motion system data: {e}")
              raise ServiceUnavailableError(f"Storage service error: {e}")
  except ServiceUnavailableError as e:
      logger.error(f"Service unavailable: {e}")
      raise HTTPException(status_code=503, detail=str(e))
  except Exception as e:
      logger.error(f"Error generating motion node: {e}", exc_info=True)
      raise HTTPException(status_code=500, detail=f"Internal error: {str(e)[:100]}")

@app.post("/Generate_navigation_comp_node") 
async def generate_navigatoincomponentsnode(request: Request):
  reqnavnode = await request.json()
  email = reqnavnode.get('email')
  project_name = reqnavnode.get('project_name')
  lock = get_project_lock(email, project_name)
  async with lock:
      robot_strucdescp = await asyncio.to_thread(
        lambda: requests.get(f"{SERVICE_URLS['storage']}/get_robot_description").json()[email][project_name]['desciption']
      )
      print("Select the navigation based on robot description", robot_strucdescp)
      nav_data = {"email": email, "project_name": project_name, "requirement": robot_strucdescp}
      result_nav = await run_async_chain_in_worker(Navigation_selectsearchbased_environmentaldriven, nav_data)
      return result_nav


@app.post("/Generate_sensor_comp_node")
async def generate_sensorincomponentsnode(request: Request):
  reqsensornode = await request.json()
  email = reqsensornode.get('email')
  project_name = reqsensornode.get('project_name')
  lock = get_project_lock(email, project_name)
  async with lock:
      robot_strucdescp = await asyncio.to_thread(
        lambda: requests.get(f"{SERVICE_URLS['storage']}/get_robot_description").json()[email][project_name]['desciption']
      )
      print("Select the sensor based on robot description",robot_strucdescp)
      sensor_data = {"email":email,"project_name":project_name,"requirement":robot_strucdescp}
      result_sensor = await run_async_chain_in_worker(Sensor_selectsearchbased_environmentaldriven, sensor_data)
      return result_sensor

@app.post("/Generate_vision_comp_node")
async def generate_visioncomponentsnode(request: Request):
  reqvisionnode = await request.json()
  email = reqvisionnode.get('email')
  project_name = reqvisionnode.get('project_name')
  requirement = reqvisionnode.get('requirement')
  lock = get_project_lock(email, project_name)
  async with lock:
      vision_data = {"email":email, "project_name":project_name, "requirement":requirement}
      result_vision = await run_async_chain_in_worker(Vision_selectsearchbased_environmentaldriven, vision_data)
      return result_vision

@app.post("/Generate_computer_comp_node")
async def generate_computercomponentsnode(request: Request): 
  reqcompnode = await request.json()
  email = reqcompnode.get('email')
  project_name = reqcompnode.get('project_name')
  requirement = reqcompnode.get('requirement')
  lock = get_project_lock(email, project_name)
  async with lock:
      computer_data = {"email":email,"project_name":project_name,"requirement":requirement}
      result_comp = await run_async_chain_in_worker(Computer_functional_system_require, computer_data)
      return result_comp
@app.post("/Generate_commu_comp_node")
async def generate_commucomponentsnode(request: Request):
  reqcommunode = await request.json()
  email = reqcommunode.get('email')
  project_name =reqcommunode.get('project_name')
  requirement = reqcommunode.get('requirement')
  lock = get_project_lock(email, project_name)
  async with lock:
      commu_data = {"email":email, "project_name":project_name, "requirement":requirement}
      result_commu = await run_async_chain_in_worker(Communication_selectsearchbased_environmentaldriven, commu_data)
      return result_commu

@app.post("/Generate_mcus_comp_node")
async def generate_mcuscomponentsnode(request: Request):
  reqcommunode = await request.json()
  email = reqcommunode.get('email')
  project_name =reqcommunode.get('project_name')
  requirement = reqcommunode.get('requirement')
  lock = get_project_lock(email, project_name)
  async with lock:
      mcus_data = {"email":email,"project_name":project_name,"requirement":requirement}
      resultmcus = await run_async_chain_in_worker(Microcontroller_selection, mcus_data)
      return resultmcus
@app.post("/Generate_software_component_node") 
async def generatesoftware_component(request: Request):
     reqsoftw = await request.json()
     email =reqsoftw.get('email')
     project_name =reqsoftw.get('project_name')
     lock = get_project_lock(email, project_name)
     async with lock:
       robot_strucdescp = await asyncio.to_thread(
         lambda: requests.get(f"{SERVICE_URLS['storage']}/get_robot_description").json()[email][project_name]['desciption']
       )
       softw_data = {"email":email,"project_name":project_name,"requirement":robot_strucdescp}
       resultsoftw = await run_async_chain_in_worker(Software_selection, softw_data)
       return resultsoftw
@app.post("/Generate_audio_comp_node")
async def generate_audiocomponentsnode(request: Request):
  reqaudionode = await request.json()
  email = reqaudionode.get("email")
  project_name = reqaudionode.get("project_name")
  requirement = reqaudionode.get("requirement")
  lock = get_project_lock(email, project_name)
  async with lock:
    audio_data = {"email":email, "project_name":project_name, "requirement":requirement}
    result_audio = await run_async_chain_in_worker(Audio_selectsearchbased_environmentaldriven, audio_data)
    return result_audio

@app.get("/token_usage")
def get_token_usage(email: str = None):
    """
    Return token usage keyed by email.
    - No param  : returns {email: {prompt_tokens, completion_tokens, total_tokens, calls, cache_hits}} for ALL accounts
    - ?email=x  : returns {email: {...}} for that single account only
    Also includes a 'global' key with server-wide totals and per_model breakdown.
    """
    with token_tracker._lock:
        per_account_snapshot = dict(token_tracker.per_account)
        global_summary = {
            "prompt_tokens": token_tracker.total_prompt_tokens,
            "completion_tokens": token_tracker.total_completion_tokens,
            "total_tokens": token_tracker.total_prompt_tokens + token_tracker.total_completion_tokens,
            "total_ai_calls": token_tracker.total_calls,
            "cache_hits_skipped": token_tracker.cache_hits,
            "per_model": dict(token_tracker.per_model),
        }

    if email:
        acct = per_account_snapshot.get(email)
        if not acct:
            return {email: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "cache_hits": 0}}
        return {email: {**acct, "total_tokens": acct.get("prompt_tokens", 0) + acct.get("completion_tokens", 0)}}

    # All accounts: {email: usage, ..., "global": {...}}
    result = {
        acct_email: {**usage, "total_tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)}
        for acct_email, usage in per_account_snapshot.items()
    }
    result["global"] = global_summary
    return result

@app.post("/token_usage/reset")
def reset_token_usage():
    """Reset all token usage counters (global + per-account)."""
    token_tracker.reset()
    return {"status": "reset", "message": "Token usage counters cleared."}

if __name__ == "__main__":
        
          uvicorn.run("collective_task_processing_manufacturing:app",host="0.0.0.0",port=9870)
         


