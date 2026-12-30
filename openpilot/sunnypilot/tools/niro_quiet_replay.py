"""Compare the actual Quiet Mode audio path and Niro EV controller offline.

From a source checkout with the Python dependencies installed, run

  PYTHONPATH=.:opendbc_repo python openpilot/sunnypilot/tools/niro_quiet_replay.py segment.rlog.zst

Pass consecutive full segments of one drive in order. No hardware or audio stream
is opened. This tool never publishes frames, edits parameters or saves a recording.
The two replays use this checkout's controller and identical recorded inputs. They
test the effect of Quiet Mode, not whether an ECU played a sound in the vehicle.
"""
import argparse
import sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import zstandard

from openpilot.cereal import log
from opendbc.car.can_definitions import CanData
from opendbc.car.hyundai.hyundaicanfd import hkg_can_fd_checksum
from opendbc.car.hyundai.interface import CarInterface

NIRO = 'KIA_NIRO_EV_2ND_GEN'
SERVICES = {'carParams', 'carParamsSP', 'can', 'sendcan', 'carControl', 'carControlSP', 'selfdriveState'}


def read_segments(paths):
  rows = []
  previous = None
  for path in paths:
    with zstandard.open(path, 'rb') as stream:
      raw = stream.read()
    segment = [e for e in log.Event.read_multiple_bytes(raw) if e.which() in SERVICES]
    segment.sort(key=lambda e: e.logMonoTime)
    if not SERVICES.issubset({e.which() for e in segment}):
      raise ValueError('Expected a full sunnypilot rlog with vehicle, controls and alert data')
    if any(e.carParams.carFingerprint != NIRO or e.carParams.notCar for e in segment if e.which() == 'carParams'):
      raise ValueError('Expected a second-generation Niro EV')
    times = [e.logMonoTime for e in segment if e.which() == 'can' and e.valid]
    if not times or (previous is not None and not 0 < times[0] - previous < 200_000_000):
      raise ValueError('Use consecutive full segments from one drive')
    previous = times[-1]
    rows.extend(segment)
  return sorted(rows, key=lambda e: e.logMonoTime)


def observations(rows):
  # SG2 EV status indicator, not a chime request. Maximum regen alone also occurs on paddle holds.
  previous = None
  edges = []
  camera_frames = 0
  for e in rows:
    if e.which() != 'can' or not e.valid:
      continue
    for frame in e.can:
      if frame.address == 0x161 and frame.src == 2:
        camera_frames += 1
      if frame.address != 0x2e0 or frame.src != 0:
        continue
      b = frame.dat
      if len(b) != 32 or hkg_can_fd_checksum(0x2e0, None, bytearray(b)) != int.from_bytes(b[:2], 'little'):
        previous = None
        continue
      flag = bool(b[23] & 2)
      if previous is not None:
        ts, counter, before = previous
        if flag != before and (b[2] - counter) % 256 == 1 and 40_000_000 <= e.logMonoTime - ts <= 160_000_000:
          edges.append(e.logMonoTime)
      previous = e.logMonoTime, b[2], flag
  if previous is None and not edges:
    raise ValueError('No usable SG2 EV status stream')
  return edges, camera_frames


def replay(rows, quiet, edges):
  # Stub only external services in this standalone process. Load the real audio code, WAV files,
  # CAN parsers and car controller. The input setting is the only difference between the runs.
  class Params:
    @staticmethod
    def get_bool(key):
      if key != 'QuietMode':
        raise KeyError(key)
      return quiet

  offline = {
    'openpilot.common.params': SimpleNamespace(Params=Params),
    'openpilot.common.hardware': SimpleNamespace(HARDWARE=SimpleNamespace(get_device_type=lambda: 'mici'), PC=True),
    'openpilot.common.swaglog': SimpleNamespace(cloudlog=None),
    'openpilot.cereal.messaging': SimpleNamespace(),
  }
  with patch.dict(sys.modules, offline):
    from openpilot.selfdrive.ui.soundd import Soundd, SAMPLE_BUFFER, SAMPLE_RATE, sound_list

    cp = next(e.carParams for e in rows if e.which() == 'carParams')
    cp_sp = next(e.carParamsSP for e in rows if e.which() == 'carParamsSP')
    ci = CarInterface(cp, cp_sp)
    with patch('openpilot.sunnypilot.selfdrive.ui.quiet_mode.Params', Params):
      sd = Soundd()
    if sd.enabled != quiet:
      raise ValueError('Quiet Mode did not load the requested setting')
    sd.current_volume = 1.
    cc = cc_sp = None
    pending, output = [], []
    audible = set()
    near = set()
    start = rows[0].logMonoTime
    poll = callback = start
    period = round(1e9 * SAMPLE_BUFFER / SAMPLE_RATE)
    alert = 0
    for e in rows:
      t = e.logMonoTime
      kind = e.which()
      if kind == 'carControl':
        cc = e.carControl
      elif kind == 'carControlSP':
        cc_sp = e.carControlSP
      elif kind == 'can':
        pending.append((t, [CanData(f.address, f.dat, f.src) for f in e.can]))
      elif kind == 'sendcan' and pending:
        # Use sendcan only as a clock. Generate both sets of messages from the recorded inputs.
        status, _ = ci.update(pending)
        pending.clear()
        if cc is not None and cc_sp is not None:
          _, messages = ci.apply(cc, cc_sp, t)
          if t - start >= 1_000_000_000 and e.valid and status.canValid:
            output.append(tuple((addr, bytes(data), bus) for addr, data, bus in messages))

      # Simulate the 20 Hz alert loop and the local speaker callback in memory.
      while min(poll, callback) <= t:
        if poll <= callback:
          sd.load_param()
          sd.update_alert(alert)
          poll += 50_000_000
        else:
          code = sd.current_alert
          if np.any(sd.get_sound_data(SAMPLE_BUFFER)):
            audible.add(sound_list[code][0])
            near.update(i for i, edge in enumerate(edges) if edge - 500_000_000 < callback < edge + 650_000_000)
          callback += period
      if kind == 'selfdriveState':
        # Use the most recent alert strictly before each poll. Older logs use the deprecated slot.
        alert = e.selfdriveState.alertSound.raw or e.selfdriveState.deprecated.alertSound.raw
    return output, audible, near, ci.CC.ccnc_lfa_steering


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('logs', type=Path, nargs='+')
  args = parser.parse_args()
  try:
    rows = read_segments(args.logs)
    edges, frames = observations(rows)
    print(f'i-Pedal flag changes {len(edges)}, camera 0x161 frames {frames}')
    off, on = (replay(rows, setting, edges) for setting in (False, True))
    if not off[0] or not on[0]:
      raise ValueError('No valid control cycles after the one-second warmup')
    for name, (_, sounds, near, _) in zip(('off', 'on'), (off, on), strict=True):
      overlap = f'nonzero output near {len(near)} of {len(edges)} flag changes' if edges else 'no flag changes to compare'
      print(f'Quiet Mode {name}, audible files {sorted(sounds)}, {overlap}')
    counts = Counter(hex(addr) for cycle in off[0] for addr, _, _ in cycle)
    differences = sum(a != b for a, b in zip_longest(off[0], on[0]))
    print(f'ccNC LFA path {off[3]}, generated messages {sum(counts.values())} {dict(counts)}')
    print(f'Generated control cycles compared {max(len(off[0]), len(on[0]))}, unequal {differences}')
    if differences:
      raise SystemExit(1)
  except (OSError, ValueError) as exc:
    parser.error(str(exc))


if __name__ == '__main__':
  main()
