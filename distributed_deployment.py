"""
Distributed Edge-Cloud Deployment System

This module provides distributed deployment capabilities for coordinated
monitoring across multiple buoys with edge-cloud synchronization.
"""

import asyncio
import aiohttp
import websockets
import json
import logging
import threading
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import numpy as np
from pathlib import Path

from sensor_fusion import FusedDetection
from threat_intelligence import ThreatIntelligence


@dataclass
class EdgeNode:
    """Edge node configuration"""
    node_id: str
    node_type: str  # 'buoy', 'vessel', 'shore_station'
    location: tuple  # lat, lon, depth
    ip_address: str
    port: int
    capabilities: List[str]  # ['hydrophone', 'sonar', 'ais', 'processing']
    status: str = 'offline'  # 'online', 'offline', 'degraded'
    last_heartbeat: datetime = None
    metadata: Dict[str, Any] = None


@dataclass
class SyncMessage:
    """Synchronization message between nodes"""
    message_id: str
    timestamp: datetime
    source_node: str
    target_nodes: List[str]
    message_type: str  # 'detection', 'threat', 'heartbeat', 'command'
    payload: Dict[str, Any]
    priority: int = 1  # 1=low, 2=medium, 3=high, 4=critical


class NodeManager:
    """Manages edge nodes and their coordination"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.node_id = config['node_id']
        self.node_type = config['node_type']
        self.location = tuple(config['location'])
        
        # Node registry
        self.nodes: Dict[str, EdgeNode] = {}
        self.local_node = EdgeNode(
            node_id=self.node_id,
            node_type=self.node_type,
            location=self.location,
            ip_address=config.get('ip_address', 'localhost'),
            port=config.get('port', 8080),
            capabilities=config.get('capabilities', ['hydrophone']),
            status='online',
            last_heartbeat=datetime.now(),
            metadata=config.get('metadata', {})
        )
        
        # Communication
        self.message_queue = asyncio.Queue()
        self.websocket_server = None
        self.client_connections = {}
        self.running = False
        
        # Synchronization
        self.sync_interval = config.get('sync_interval_seconds', 30)
        self.heartbeat_interval = config.get('heartbeat_interval_seconds', 10)
        self.max_node_offline_seconds = config.get('max_node_offline_seconds', 60)
        
        logging.info(f"NodeManager initialized for {self.node_id}")
    
    async def start(self):
        """Start node manager"""
        self.running = True
        
        # Start WebSocket server
        await self._start_websocket_server()
        
        # Start background tasks
        asyncio.create_task(self._heartbeat_worker())
        asyncio.create_task(self._sync_worker())
        asyncio.create_task(self._health_monitor())
        
        logging.info(f"Node {self.node_id} started")
    
    async def stop(self):
        """Stop node manager"""
        self.running = False
        if self.websocket_server:
            self.websocket_server.close()
            await self.websocket_server.wait_closed()
        logging.info(f"Node {self.node_id} stopped")
    
    async def _start_websocket_server(self):
        """Start WebSocket server for node communication"""
        async def handle_connection(websocket, path):
            try:
                await self._handle_client_connection(websocket)
            except Exception as e:
                logging.error(f"Error handling client connection: {e}")
        
        self.websocket_server = await websockets.serve(
            handle_connection, 
            self.local_node.ip_address, 
            self.local_node.port
        )
        logging.info(f"WebSocket server started on {self.local_node.ip_address}:{self.local_node.port}")
    
    async def _handle_client_connection(self, websocket):
        """Handle incoming client connection"""
        remote_node_id = None
        try:
            async for message in websocket:
                data = json.loads(message)
                sync_msg = SyncMessage(
                    message_id=data['message_id'],
                    timestamp=datetime.fromisoformat(data['timestamp']),
                    source_node=data['source_node'],
                    target_nodes=data['target_nodes'],
                    message_type=data['message_type'],
                    payload=data['payload'],
                    priority=data.get('priority', 1)
                )
                
                remote_node_id = sync_msg.source_node
                self.client_connections[remote_node_id] = websocket
                
                await self._process_sync_message(sync_msg)
                
        except Exception as e:
            logging.error(f"Error in client connection: {e}")
        finally:
            if remote_node_id and remote_node_id in self.client_connections:
                del self.client_connections[remote_node_id]
    
    async def _process_sync_message(self, message: SyncMessage):
        """Process incoming synchronization message"""
        try:
            if message.message_type == 'heartbeat':
                await self._handle_heartbeat(message)
            elif message.message_type == 'detection':
                await self._handle_detection_sync(message)
            elif message.message_type == 'threat':
                await self._handle_threat_sync(message)
            elif message.message_type == 'command':
                await self._handle_command(message)
            
        except Exception as e:
            logging.error(f"Error processing sync message: {e}")
    
    async def _handle_heartbeat(self, message: SyncMessage):
        """Handle heartbeat message"""
        node_data = message.payload
        
        if message.source_node not in self.nodes:
            # Register new node
            self.nodes[message.source_node] = EdgeNode(
                node_id=node_data['node_id'],
                node_type=node_data['node_type'],
                location=tuple(node_data['location']),
                ip_address=node_data['ip_address'],
                port=node_data['port'],
                capabilities=node_data['capabilities'],
                status='online',
                last_heartbeat=message.timestamp,
                metadata=node_data.get('metadata', {})
            )
            logging.info(f"Registered new node: {message.source_node}")
        else:
            # Update existing node
            self.nodes[message.source_node].status = 'online'
            self.nodes[message.source_node].last_heartbeat = message.timestamp
    
    async def _handle_detection_sync(self, message: SyncMessage):
        """Handle detection synchronization"""
        detection_data = message.payload
        logging.info(f"Received detection sync from {message.source_node}: {detection_data['detection_id']}")
        
        # Forward to local processing if needed
        if hasattr(self, 'detection_callback'):
            self.detection_callback(detection_data)
    
    async def _handle_threat_sync(self, message: SyncMessage):
        """Handle threat intelligence synchronization"""
        threat_data = message.payload
        logging.info(f"Received threat sync from {message.source_node}: {threat_data['threat_id']}")
        
        # Forward to local threat intelligence
        if hasattr(self, 'threat_callback'):
            self.threat_callback(threat_data)
    
    async def _handle_command(self, message: SyncMessage):
        """Handle command message"""
        command = message.payload
        logging.info(f"Received command from {message.source_node}: {command['command']}")
        
        # Execute command locally
        if hasattr(self, 'command_callback'):
            self.command_callback(command)
    
    async def _heartbeat_worker(self):
        """Send periodic heartbeat messages"""
        while self.running:
            try:
                heartbeat_msg = SyncMessage(
                    message_id=f"heartbeat_{time.time()}",
                    timestamp=datetime.now(),
                    source_node=self.node_id,
                    target_nodes=['all'],
                    message_type='heartbeat',
                    payload=asdict(self.local_node),
                    priority=1
                )
                
                await self._broadcast_message(heartbeat_msg)
                await asyncio.sleep(self.heartbeat_interval)
                
            except Exception as e:
                logging.error(f"Error in heartbeat worker: {e}")
                await asyncio.sleep(self.heartbeat_interval)
    
    async def _sync_worker(self):
        """Process message queue and synchronization"""
        while self.running:
            try:
                # Process queued messages
                while not self.message_queue.empty():
                    message = await self.message_queue.get()
                    await self._send_message(message)
                
                await asyncio.sleep(1)
                
            except Exception as e:
                logging.error(f"Error in sync worker: {e}")
    
    async def _health_monitor(self):
        """Monitor node health and connectivity"""
        while self.running:
            try:
                current_time = datetime.now()
                offline_threshold = timedelta(seconds=self.max_node_offline_seconds)
                
                for node_id, node in self.nodes.items():
                    if node.last_heartbeat:
                        time_since_heartbeat = current_time - node.last_heartbeat
                        if time_since_heartbeat > offline_threshold:
                            if node.status != 'offline':
                                node.status = 'offline'
                                logging.warning(f"Node {node_id} marked as offline")
                
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                logging.error(f"Error in health monitor: {e}")
    
    async def _broadcast_message(self, message: SyncMessage):
        """Broadcast message to all connected nodes"""
        message_data = {
            'message_id': message.message_id,
            'timestamp': message.timestamp.isoformat(),
            'source_node': message.source_node,
            'target_nodes': message.target_nodes,
            'message_type': message.message_type,
            'payload': message.payload,
            'priority': message.priority
        }
        
        message_json = json.dumps(message_data)
        
        # Send to all connected clients
        for node_id, websocket in self.client_connections.items():
            try:
                await websocket.send(message_json)
            except Exception as e:
                logging.error(f"Error sending to {node_id}: {e}")
    
    async def _send_message(self, message: SyncMessage):
        """Send message to specific targets"""
        if 'all' in message.target_nodes:
            await self._broadcast_message(message)
        else:
            # Send to specific nodes
            for target_node in message.target_nodes:
                if target_node in self.client_connections:
                    try:
                        message_data = {
                            'message_id': message.message_id,
                            'timestamp': message.timestamp.isoformat(),
                            'source_node': message.source_node,
                            'target_nodes': message.target_nodes,
                            'message_type': message.message_type,
                            'payload': message.payload,
                            'priority': message.priority
                        }
                        await self.client_connections[target_node].send(json.dumps(message_data))
                    except Exception as e:
                        logging.error(f"Error sending to {target_node}: {e}")
    
    async def connect_to_node(self, node_ip: str, node_port: int):
        """Connect to another node"""
        try:
            uri = f"ws://{node_ip}:{node_port}"
            websocket = await websockets.connect(uri)
            
            # Start listening for messages
            asyncio.create_task(self._listen_to_node(websocket))
            
            logging.info(f"Connected to node at {node_ip}:{node_port}")
            
        except Exception as e:
            logging.error(f"Failed to connect to {node_ip}:{node_port}: {e}")
    
    async def _listen_to_node(self, websocket):
        """Listen for messages from connected node"""
        try:
            async for message in websocket:
                data = json.loads(message)
                sync_msg = SyncMessage(
                    message_id=data['message_id'],
                    timestamp=datetime.fromisoformat(data['timestamp']),
                    source_node=data['source_node'],
                    target_nodes=data['target_nodes'],
                    message_type=data['message_type'],
                    payload=data['payload'],
                    priority=data.get('priority', 1)
                )
                
                await self._process_sync_message(sync_msg)
                
        except Exception as e:
            logging.error(f"Error listening to node: {e}")
    
    async def sync_detection(self, detection: FusedDetection, target_nodes: List[str] = None):
        """Synchronize detection with other nodes"""
        if target_nodes is None:
            target_nodes = ['all']
        
        message = SyncMessage(
            message_id=f"detection_{detection.detection_id}",
            timestamp=datetime.now(),
            source_node=self.node_id,
            target_nodes=target_nodes,
            message_type='detection',
            payload={
                'detection_id': detection.detection_id,
                'timestamp': detection.timestamp.isoformat(),
                'location': detection.location,
                'detection_type': detection.detection_type,
                'confidence': detection.confidence,
                'threat_level': detection.threat_level,
                'contributing_sensors': detection.contributing_sensors,
                'fusion_method': detection.fusion_method
            },
            priority=3  # High priority for detections
        )
        
        await self.message_queue.put(message)
    
    async def sync_threat(self, threat: ThreatIntelligence, target_nodes: List[str] = None):
        """Synchronize threat intelligence with other nodes"""
        if target_nodes is None:
            target_nodes = ['all']
        
        message = SyncMessage(
            message_id=f"threat_{threat.threat_id}",
            timestamp=datetime.now(),
            source_node=self.node_id,
            target_nodes=target_nodes,
            message_type='threat',
            payload={
                'threat_id': threat.threat_id,
                'timestamp': threat.timestamp.isoformat(),
                'threat_type': threat.threat_type,
                'location': threat.location,
                'confidence': threat.confidence,
                'severity': threat.severity,
                'source': threat.source,
                'evidence': threat.evidence
            },
            priority=4  # Critical priority for threats
        )
        
        await self.message_queue.put(message)
    
    def get_network_status(self) -> Dict[str, Any]:
        """Get current network status"""
        online_nodes = [n for n in self.nodes.values() if n.status == 'online']
        offline_nodes = [n for n in self.nodes.values() if n.status == 'offline']
        
        return {
            'local_node': asdict(self.local_node),
            'total_nodes': len(self.nodes),
            'online_nodes': len(online_nodes),
            'offline_nodes': len(offline_nodes),
            'node_details': {node_id: asdict(node) for node_id, node in self.nodes.items()},
            'active_connections': len(self.client_connections)
        }


class CloudSyncManager:
    """Manages synchronization with cloud services"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.cloud_endpoint = config.get('cloud_endpoint', 'https://api.maritime-security.com')
        self.api_key = config.get('api_key', '')
        self.sync_enabled = config.get('sync_enabled', False)
        self.sync_interval = config.get('sync_interval_minutes', 15)
        
        # Data buffers
        self.pending_detections = []
        self.pending_threats = []
        self.last_sync = datetime.now()
        
        logging.info("CloudSyncManager initialized")
    
    async def sync_with_cloud(self):
        """Synchronize data with cloud services"""
        if not self.sync_enabled or not self.api_key:
            return
        
        try:
            async with aiohttp.ClientSession() as session:
                # Upload detections
                if self.pending_detections:
                    await self._upload_detections(session)
                
                # Upload threats
                if self.pending_threats:
                    await self._upload_threats(session)
                
                # Download updates
                await self._download_updates(session)
                
                self.last_sync = datetime.now()
                logging.info("Cloud synchronization completed")
                
        except Exception as e:
            logging.error(f"Cloud sync error: {e}")
    
    async def _upload_detections(self, session: aiohttp.ClientSession):
        """Upload pending detections to cloud"""
        upload_data = {
            'detections': self.pending_detections,
            'timestamp': datetime.now().isoformat()
        }
        
        headers = {'Authorization': f'Bearer {self.api_key}'}
        
        async with session.post(
            f"{self.cloud_endpoint}/detections",
            json=upload_data,
            headers=headers
        ) as response:
            if response.status == 200:
                self.pending_detections.clear()
                logging.info("Detections uploaded to cloud")
            else:
                logging.error(f"Failed to upload detections: {response.status}")
    
    async def _upload_threats(self, session: aiohttp.ClientSession):
        """Upload pending threats to cloud"""
        upload_data = {
            'threats': self.pending_threats,
            'timestamp': datetime.now().isoformat()
        }
        
        headers = {'Authorization': f'Bearer {self.api_key}'}
        
        async with session.post(
            f"{self.cloud_endpoint}/threats",
            json=upload_data,
            headers=headers
        ) as response:
            if response.status == 200:
                self.pending_threats.clear()
                logging.info("Threats uploaded to cloud")
            else:
                logging.error(f"Failed to upload threats: {response.status}")
    
    async def _download_updates(self, session: aiohttp.ClientSession):
        """Download updates from cloud"""
        headers = {'Authorization': f'Bearer {self.api_key}'}
        
        async with session.get(
            f"{self.cloud_endpoint}/updates",
            headers=headers
        ) as response:
            if response.status == 200:
                updates = await response.json()
                logging.info(f"Downloaded {len(updates.get('items', []))} updates from cloud")
                return updates
            else:
                logging.error(f"Failed to download updates: {response.status}")
                return None
    
    def queue_detection(self, detection_data: Dict[str, Any]):
        """Queue detection for cloud sync"""
        self.pending_detections.append(detection_data)
    
    def queue_threat(self, threat_data: Dict[str, Any]):
        """Queue threat for cloud sync"""
        self.pending_threats.append(threat_data)


class DistributedDeploymentManager:
    """Main manager for distributed edge-cloud deployment"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.node_manager = NodeManager(config.get('node', {}))
        self.cloud_sync = CloudSyncManager(config.get('cloud', {}))
        self.running = False
        
        # Callbacks
        self.detection_callbacks = []
        self.threat_callbacks = []
        
        logging.info("DistributedDeploymentManager initialized")
    
    async def start(self):
        """Start distributed deployment system"""
        self.running = True
        
        # Start node manager
        await self.node_manager.start()
        
        # Start cloud sync
        asyncio.create_task(self._cloud_sync_worker())
        
        # Connect to other nodes from config
        for node_config in self.config.get('connect_to_nodes', []):
            await self.node_manager.connect_to_node(
                node_config['ip'], 
                node_config['port']
            )
        
        logging.info("Distributed deployment system started")
    
    async def stop(self):
        """Stop distributed deployment system"""
        self.running = False
        await self.node_manager.stop()
        logging.info("Distributed deployment system stopped")
    
    async def _cloud_sync_worker(self):
        """Background worker for cloud synchronization"""
        while self.running:
            try:
                await self.cloud_sync.sync_with_cloud()
                await asyncio.sleep(self.cloud_sync.sync_interval * 60)
            except Exception as e:
                logging.error(f"Cloud sync worker error: {e}")
                await asyncio.sleep(60)
    
    async def distribute_detection(self, detection: FusedDetection):
        """Distribute detection across network"""
        # Sync with edge nodes
        await self.node_manager.sync_detection(detection)
        
        # Queue for cloud sync
        detection_data = {
            'detection_id': detection.detection_id,
            'timestamp': detection.timestamp.isoformat(),
            'location': detection.location,
            'confidence': detection.confidence,
            'threat_level': detection.threat_level
        }
        self.cloud_sync.queue_detection(detection_data)
        
        # Call local callbacks
        for callback in self.detection_callbacks:
            try:
                callback(detection)
            except Exception as e:
                logging.error(f"Error in detection callback: {e}")
    
    async def distribute_threat(self, threat: ThreatIntelligence):
        """Distribute threat intelligence across network"""
        # Sync with edge nodes
        await self.node_manager.sync_threat(threat)
        
        # Queue for cloud sync
        threat_data = {
            'threat_id': threat.threat_id,
            'timestamp': threat.timestamp.isoformat(),
            'threat_type': threat.threat_type,
            'location': threat.location,
            'severity': threat.severity
        }
        self.cloud_sync.queue_threat(threat_data)
        
        # Call local callbacks
        for callback in self.threat_callbacks:
            try:
                callback(threat)
            except Exception as e:
                logging.error(f"Error in threat callback: {e}")
    
    def add_detection_callback(self, callback: callable):
        """Add detection callback"""
        self.detection_callbacks.append(callback)
    
    def add_threat_callback(self, callback: callable):
        """Add threat callback"""
        self.threat_callbacks.append(callback)
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get complete system status"""
        return {
            'running': self.running,
            'network_status': self.node_manager.get_network_status(),
            'cloud_sync': {
                'enabled': self.cloud_sync.sync_enabled,
                'last_sync': self.cloud_sync.last_sync.isoformat(),
                'pending_detections': len(self.cloud_sync.pending_detections),
                'pending_threats': len(self.cloud_sync.pending_threats)
            }
        }


def create_distributed_deployment_manager(config: Dict[str, Any]) -> DistributedDeploymentManager:
    """Create distributed deployment manager"""
    return DistributedDeploymentManager(config)