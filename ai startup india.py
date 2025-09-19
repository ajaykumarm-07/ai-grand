#!/usr/bin/env python3
"""
Generate realistic hydrophone audio data for maritime security testing

This script creates synthetic underwater acoustic data with various maritime
scenarios including normal operation, marine life, vessels, and threat events.
"""
import numpy as np
try:
    import soundfile as sf
except ImportError:
    print("Warning: soundfile not available, generating placeholder file")
    sf = None
    
from scipy import signal
import argparse
import time
from pathlib import Path

def generate_maritime_scenarios(duration=60, sample_rate=44100, scenario='mixed'):
    """Generate realistic maritime acoustic scenarios"""
    
    print(f"🌊 Generating {scenario} maritime scenario ({duration}s @ {sample_rate}Hz)")
    
    # Time array
    t = np.linspace(0, duration, int(duration * sample_rate), False)
    
    # Base underwater ambient noise
    ambient = generate_ambient_noise(t, sample_rate)
    
    if scenario == 'normal':
        # Normal underwater environment
        audio = ambient
        audio = add_marine_life(audio, t, sample_rate, intensity=0.3)
        
    elif scenario == 'vessel_transit':
        # Ship/vessel passing by
        audio = ambient
        audio = add_ship_noise(audio, t, sample_rate, ship_type='cargo')
        audio = add_marine_life(audio, t, sample_rate, intensity=0.1)
        
    elif scenario == 'submarine_activity':
        # Submarine detection scenario
        audio = ambient
        audio = add_submarine_signature(audio, t, sample_rate)
        
    elif scenario == 'explosion_event':
        # Underwater explosion
        audio = ambient
        audio = add_explosion_signature(audio, t, sample_rate)
        
    elif scenario == 'drone_activity':
        # Underwater drone/UUV
        audio = ambient
        audio = add_drone_signature(audio, t, sample_rate)
        
    else:  # 'mixed' - default
        # Complex scenario with multiple events
        audio = ambient
        
        # Add events at different times
        events = [
            (0, 15, 'normal'),
            (15, 25, 'marine_life'),
            (25, 40, 'vessel'),
            (40, 50, 'submarine'),
            (50, 60, 'explosion')
        ]
        
        for start_time, end_time, event_type in events:
            start_idx = int(start_time * sample_rate)
            end_idx = int(end_time * sample_rate)
            segment = t[start_idx:end_idx]
            
            if event_type == 'marine_life':
                audio[start_idx:end_idx] = add_marine_life(
                    audio[start_idx:end_idx], segment, sample_rate, intensity=0.5
                )
            elif event_type == 'vessel':
                audio[start_idx:end_idx] = add_ship_noise(
                    audio[start_idx:end_idx], segment, sample_rate
                )
            elif event_type == 'submarine':
                audio[start_idx:end_idx] = add_submarine_signature(
                    audio[start_idx:end_idx], segment, sample_rate, intensity=0.4
                )
            elif event_type == 'explosion':
                audio[start_idx:end_idx] = add_explosion_signature(
                    audio[start_idx:end_idx], segment, sample_rate
                )
    
    return audio

def generate_ambient_noise(t, sample_rate):
    """Generate realistic underwater ambient noise"""
    # Base noise with underwater characteristics
    ambient = 0.05 * np.random.normal(0, 1, len(t))
    
    # Apply underwater acoustic filtering (low-pass)
    sos = signal.butter(6, 2000, 'lp', fs=sample_rate, output='sos')
    ambient = signal.sosfilt(sos, ambient)
    
    # Add thermal noise (very low frequency)
    thermal = 0.02 * np.sin(2 * np.pi * 0.1 * t) + 0.01 * np.sin(2 * np.pi * 0.3 * t)
    ambient += thermal
    
    # Add distant wave action
    wave_noise = 0.03 * np.sin(2 * np.pi * 0.5 * t) * np.random.random(len(t))
    ambient += wave_noise
    
    return ambient

def add_marine_life(audio, t, sample_rate, intensity=0.3):
    """Add marine life sounds (dolphins, whales, etc.)"""
    enhanced_audio = audio.copy()
    
    # Dolphin-like clicks
    num_clicks = int(len(t) / sample_rate * 2)  # 2 clicks per second average
    for _ in range(num_clicks):
        click_time = np.random.uniform(0, len(t) / sample_rate)
        click_idx = int(click_time * sample_rate)
        
        if click_idx < len(enhanced_audio) - 1000:
            # Generate click sound
            click_duration = 0.05  # 50ms
            click_samples = int(click_duration * sample_rate)
            click_t = np.linspace(0, click_duration, click_samples)
            
            # Multi-frequency click
            click = intensity * (
                0.5 * np.sin(2 * np.pi * 8000 * click_t) +
                0.3 * np.sin(2 * np.pi * 12000 * click_t)
            ) * np.exp(-20 * click_t)
            
            enhanced_audio[click_idx:click_idx + len(click)] += click
    
    # Whale-like low-frequency calls
    num_calls = max(1, int(len(t) / sample_rate / 10))  # Every 10 seconds
    for _ in range(num_calls):
        call_time = np.random.uniform(0, len(t) / sample_rate - 2)
        call_idx = int(call_time * sample_rate)
        
        if call_idx < len(enhanced_audio) - sample_rate * 2:
            # Generate whale call
            call_duration = 2.0  # 2 seconds
            call_samples = int(call_duration * sample_rate)
            call_t = np.linspace(0, call_duration, call_samples)
            
            # Frequency sweep from 200Hz to 800Hz
            freq_sweep = 200 + 600 * call_t / call_duration
            call = intensity * 0.2 * np.sin(2 * np.pi * freq_sweep * call_t)
            call *= np.exp(-0.5 * call_t)  # Decay
            
            enhanced_audio[call_idx:call_idx + len(call)] += call
    
    return enhanced_audio

def add_ship_noise(audio, t, sample_rate, ship_type='cargo'):
    """Add ship engine noise and propeller cavitation"""
    enhanced_audio = audio.copy()
    
    # Ship engine frequencies depend on type
    if ship_type == 'cargo':
        engine_freqs = [45, 90, 135, 180]  # Large diesel engine harmonics
        intensity = 0.15
    elif ship_type == 'military':
        engine_freqs = [60, 120, 240]  # Different engine signature
        intensity = 0.10  # Quieter (military stealth)
    else:
        engine_freqs = [50, 100, 200]  # Generic
        intensity = 0.12
    
    # Engine noise with Doppler effect (ship passing)
    doppler_factor = 1.0 + 0.1 * np.sin(2 * np.pi * 0.1 * t)  # Slight Doppler
    
    for freq in engine_freqs:
        engine_component = intensity * np.sin(2 * np.pi * freq * doppler_factor * t)
        engine_component *= np.exp(-0.1 * np.abs(t - len(t)/(2*sample_rate)))  # Peak in middle
        enhanced_audio += engine_component
    
    # Propeller cavitation (higher frequency, intermittent)
    prop_freq = np.random.uniform(800, 1200)
    prop_noise = 0.05 * np.sin(2 * np.pi * prop_freq * t)
    prop_noise *= (1 + 0.5 * np.sin(2 * np.pi * 5 * t))  # Modulation
    prop_noise *= np.exp(-0.2 * np.abs(t - len(t)/(2*sample_rate)))
    
    enhanced_audio += prop_noise
    
    return enhanced_audio

def add_submarine_signature(audio, t, sample_rate, intensity=0.3):
    """Add submarine acoustic signature"""
    enhanced_audio = audio.copy()
    
    # Submarine characteristics: very low frequency, quieter
    # Main propulsion (very low frequency)
    sub_freq = np.random.uniform(20, 40)  # Very low frequency
    sub_engine = intensity * 0.3 * np.sin(2 * np.pi * sub_freq * t)
    
    # Add some higher harmonics
    sub_engine += intensity * 0.1 * np.sin(2 * np.pi * sub_freq * 2 * t)
    sub_engine += intensity * 0.05 * np.sin(2 * np.pi * sub_freq * 3 * t)
    
    # Transient events (machinery, hull creaking)
    num_transients = max(1, int(len(t) / sample_rate / 5))
    for _ in range(num_transients):
        transient_time = np.random.uniform(0, len(t) / sample_rate)
        transient_idx = int(transient_time * sample_rate)
        
        if transient_idx < len(enhanced_audio) - 1000:
            # Metallic ping or creak
            transient_duration = 0.1
            transient_samples = int(transient_duration * sample_rate)
            transient_t = np.linspace(0, transient_duration, transient_samples)
            
            transient = intensity * 0.2 * np.sin(2 * np.pi * 800 * transient_t)
            transient *= np.exp(-10 * transient_t)
            
            enhanced_audio[transient_idx:transient_idx + len(transient)] += transient
    
    enhanced_audio += sub_engine
    return enhanced_audio

def add_explosion_signature(audio, t, sample_rate):
    """Add underwater explosion signature"""
    enhanced_audio = audio.copy()
    
    # Explosion occurs in the middle of the segment
    explosion_time = len(t) // 2
    explosion_idx = explosion_time
    
    # Explosion characteristics: sudden high-energy, broad spectrum
    explosion_duration = 0.5  # 500ms
    explosion_samples = int(explosion_duration * sample_rate)
    explosion_t = np.linspace(0, explosion_duration, explosion_samples)
    
    # Initial blast (high energy, broad spectrum)
    blast = 2.0 * np.random.normal(0, 1, explosion_samples)
    
    # Apply explosion envelope (sharp attack, slow decay)
    envelope = np.exp(-8 * explosion_t)
    blast *= envelope
    
    # Add some low-frequency rumble
    rumble = 0.5 * np.sin(2 * np.pi * 30 * explosion_t) * envelope
    blast += rumble
    
    # Bubble pulse (secondary oscillation)
    bubble_freq = 15  # Hz
    bubble_pulse = 0.3 * np.sin(2 * np.pi * bubble_freq * explosion_t)
    bubble_pulse *= np.exp(-2 * explosion_t)
    blast += bubble_pulse
    
    # Insert explosion into audio
    start_idx = max(0, explosion_idx - len(blast) // 2)
    end_idx = min(len(enhanced_audio), start_idx + len(blast))
    insert_length = end_idx - start_idx
    
    enhanced_audio[start_idx:end_idx] += blast[:insert_length]
    
    return enhanced_audio

def add_drone_signature(audio, t, sample_rate, intensity=0.2):
    """Add underwater drone/UUV signature"""
    enhanced_audio = audio.copy()
    
    # Drone characteristics: electric motor, propeller, navigation sonar
    
    # Electric motor hum (higher frequency than diesel)
    motor_freq = np.random.uniform(400, 800)
    motor_noise = intensity * np.sin(2 * np.pi * motor_freq * t)
    motor_noise *= (1 + 0.2 * np.sin(2 * np.pi * 3 * t))  # Slight modulation
    
    # Propeller (smaller, faster)
    prop_freq = np.random.uniform(1000, 2000)
    prop_noise = intensity * 0.5 * np.sin(2 * np.pi * prop_freq * t)
    prop_noise *= (1 + 0.3 * np.sin(2 * np.pi * 7 * t))  # Blade rate modulation
    
    # Navigation sonar pings
    num_pings = max(1, int(len(t) / sample_rate / 2))  # Every 2 seconds
    for i in range(num_pings):
        ping_time = i * 2.0 + np.random.uniform(-0.2, 0.2)
        ping_idx = int(ping_time * sample_rate)
        
        if ping_idx < len(enhanced_audio) - 1000:
            # Generate sonar ping
            ping_duration = 0.02  # 20ms
            ping_samples = int(ping_duration * sample_rate)
            ping_t = np.linspace(0, ping_duration, ping_samples)
            
            ping_freq = 50000  # 50kHz sonar
            ping = intensity * np.sin(2 * np.pi * ping_freq * ping_t)
            ping *= np.exp(-50 * ping_t)  # Sharp decay
            
            if ping_idx + len(ping) < len(enhanced_audio):
                enhanced_audio[ping_idx:ping_idx + len(ping)] += ping
    
    enhanced_audio += motor_noise + prop_noise
    return enhanced_audio

def save_audio_file(audio, sample_rate, filename):
    """Save audio to file with fallback options"""
    try:
        if sf is not None:
            # Use soundfile if available
            sf.write(filename, audio, sample_rate)
            print(f"✅ Audio saved using soundfile: {filename}")
        else:
            # Fallback: save as raw numpy array
            np.save(filename.replace('.wav', '.npy'), audio)
            print(f"⚠️  Saved as numpy array (soundfile not available): {filename.replace('.wav', '.npy')}")
            
            # Create a simple placeholder WAV file
            with open(filename, 'w') as f:
                f.write(f"# Placeholder audio file\n")
                f.write(f"# Duration: {len(audio) / sample_rate:.1f}s\n")
                f.write(f"# Sample Rate: {sample_rate}Hz\n")
                f.write(f"# Samples: {len(audio)}\n")
                f.write(f"# Use numpy array: {filename.replace('.wav', '.npy')}\n")
    
    except Exception as e:
        print(f"❌ Error saving audio: {e}")
        # Final fallback: just create placeholder
        with open(filename, 'w') as f:
            f.write(f"# Audio placeholder - generation failed\n")
            f.write(f"# Error: {e}\n")

def main():
    """Main execution with enhanced argument parsing"""
    parser = argparse.ArgumentParser(
        description="Generate realistic hydrophone audio for maritime security testing"
    )
    parser.add_argument('--duration', type=int, default=60, 
                       help='Duration in seconds')
    parser.add_argument('--sample-rate', type=int, default=44100, 
                       help='Sample rate in Hz')
    parser.add_argument('--output', type=str, default='hydrophone1.wav', 
                       help='Output filename')
    parser.add_argument('--scenario', type=str, default='mixed',
                       choices=['normal', 'vessel_transit', 'submarine_activity', 
                               'explosion_event', 'drone_activity', 'mixed'],
                       help='Maritime scenario type')
    parser.add_argument('--list-scenarios', action='store_true',
                       help='List available scenarios and exit')
    
    args = parser.parse_args()
    
    if args.list_scenarios:
        print("🌊 Available Maritime Acoustic Scenarios:")
        print("  normal          - Quiet underwater environment with marine life")
        print("  vessel_transit  - Surface vessel passing through area")
        print("  submarine_activity - Submarine detection scenario")
        print("  explosion_event - Underwater explosion signature")
        print("  drone_activity  - Underwater drone/UUV operation")
        print("  mixed          - Complex multi-event scenario (default)")
        return
    
    print("🌊 Maritime Security Platform - Audio Generation")
    print("=" * 60)
    
    start_time = time.time()
    
    # Generate audio based on scenario
    audio = generate_maritime_scenarios(
        duration=args.duration,
        sample_rate=args.sample_rate,
        scenario=args.scenario
    )
    
    # Normalize audio to prevent clipping
    max_amplitude = np.max(np.abs(audio))
    if max_amplitude > 0:
        audio = audio / max_amplitude * 0.8
    
    # Save to file
    save_audio_file(audio, args.sample_rate, args.output)
    
    generation_time = time.time() - start_time
    
    # Display statistics
    print(f"\n📊 Audio Statistics:")
    print(f"   Duration: {args.duration}s")
    print(f"   Sample Rate: {args.sample_rate}Hz")
    print(f"   Samples: {len(audio):,}")
    print(f"   Scenario: {args.scenario}")
    print(f"   Peak Amplitude: {max_amplitude:.3f}")
    print(f"   RMS Level: {np.sqrt(np.mean(audio**2)):.3f}")
    print(f"   Generation Time: {generation_time:.2f}s")
    
    print(f"\n✅ Hydrophone audio generation complete!")
    print(f"   File: {args.output}")
    print(f"   Ready for use with: python edge_node.py --stream {args.output}")

if __name__ == "__main__":
    main()