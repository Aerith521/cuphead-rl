"""Wire protocol shared with plugin/CupheadRLBridge/Proto.cs. Keep the two in sync."""

CMD_STEP = 1
CMD_RESET = 2     # arg0 start stage (0 = start), arg1 player HP override (0 = default), argf settle seconds (plugin >= 0.3)
                  # arg0 bit8 = live: the reset ends the moment the stage begins (plugin >= 0.3.11)
CMD_CONFIG = 3
CMD_OBSERVE = 4
CMD_RELEASE = 5
CMD_DUMP = 6
CMD_USE_SHM = 7   # reply over TCP, then all further commands go through shared memory
CMD_HUMAN_STEP = 8  # a person plays for arg1 frames; reply = observation + [human action mask]
CMD_ENTER = 9  # plugin >= 0.3.12: from a menu into the Saltbaker fight (arg0 save slot, arg1 difficulty)

STATUS_OK = 0
STATUS_ERROR = 1

# Action bits
A_LEFT, A_RIGHT, A_UP, A_DOWN = 1, 2, 4, 8
A_JUMP, A_SHOOT, A_DASH, A_SUPER, A_LOCK = 16, 32, 64, 128, 256

# Observation layout. The first EXT floats are the v0.2 layout; plugin 0.3 appends the rest.
HEADER, MAX_HAZ, HAZ_DIM = 24, 16, 6
EXT = HEADER + MAX_HAZ * HAZ_DIM  # 120
EXT_LEN = 16
SOLID0, MAX_SOLID, SOLID_DIM = EXT + EXT_LEN, 12, 5
TARGET0, MAX_TARGET, TARGET_DIM = SOLID0 + MAX_SOLID * SOLID_DIM, 6, 4
# plugin 0.3.6 appends the player's own collider (bounds centre x, y, size w, h; zeros if none) and one id
# per hazard slot that stays the same while that collider exists (1..8388607; 0 = empty slot)
PBOX0 = TARGET0 + MAX_TARGET * TARGET_DIM    # 220
HAZ_ID0 = PBOX0 + 4                          # 224
OBS_LEN_V036 = HAZ_ID0 + MAX_HAZ             # 240: has the player box and hazard ids
# plugin 0.3.7 appends Saltbaker stage-2 turret damage (zeros in other fights). A turret's damage reaches the
# boss only when it dies (a 47 HP lump on Regular); these let the reward pay for it while it is dealt.
TURRET0 = OBS_LEN_V036                       # 240
I_TURRET_UNPAID = TURRET0      # damage on the turrets' current lives, not yet passed on to the boss
I_TURRET_PAID = TURRET0 + 1    # boss HP taken by turret deaths this fight
I_TURRET_KILLS = TURRET0 + 2   # turret deaths paid to the boss this fight
I_TURRET_HP = TURRET0 + 3      # a turret's full health (0 until one is hit)
OBS_LEN_V037 = TURRET0 + 4                   # 244
# plugin 0.3.8 appends (SaltState.cs) the pit (any level; LevelPit hurts the player when their transform y
# drops below its line: 38% of Saltbaker stage-4 hits, never a hazard box), then Saltbaker state that is no
# box. Zeros if absent.
SALT0 = OBS_LEN_V037                         # 244
I_PIT_ON = SALT0               # 1 if the level has a pit
I_PIT_Y = SALT0 + 1            # its line: hurt when I_P_FEET_Y drops below it
I_P_FEET_Y = SALT0 + 2         # the player's transform y (what the pit compares, not the box)
I_CAM_X, I_CAM_Y = SALT0 + 3, SALT0 + 4
NEXT_ATTACK0, N_NEXT_ATTACK = SALT0 + 5, 4   # SaltbakerLevelSaltbaker.timeToNextAttack[0..3]
I_TURRET_NEXT = SALT0 + 9      # the next turret to fire
I_TURRET_DIR = SALT0 + 10
I_BOSS_ON_LEFT = SALT0 + 11
I_PHASE2_STARTED = SALT0 + 12
I_PHASE2_HP_PRED = SALT0 + 13
TURRET_ST0, TURRET_ST_DIM = SALT0 + 14, 4    # 4 turrets: activated, health, shoots pink, x
I_BOUNCER_DEAD = SALT0 + 30    # stage 3
I_PILLAR_TIMER = SALT0 + 31    # stage 4: pillar handler phaseTimer
I_SUPPRESS_CENTER = SALT0 + 32
I_HEART_DX, I_HEART_DY, I_HEART_SPEED, I_HEART_MOVING = SALT0 + 33, SALT0 + 34, SALT0 + 35, SALT0 + 36
I_Y_SCROLL = SALT0 + 37
I_CRACK_ON = SALT0 + 38
OBS_LEN = SALT0 + 39                         # 283
OBS_LEN_V03 = PBOX0  # 220 floats from plugin 0.3.1-0.3.5 (and in their recordings): no player box, no ids
OLD_LENS = (OBS_LEN_V03, OBS_LEN_V036, OBS_LEN_V037)  # older observation lengths, padded with zeros to OBS_LEN

I_FRAME = 0
I_LEVEL_TIME = 1
I_STARTED = 2
I_ENDING = 3
I_WON = 4
I_DEAD = 5
I_BOSS_HP = 6
I_BOSS_HP_MAX = 7
I_BOSS_PHASE = 8      # 0 small slime, 1 big slime, 2 tombstone, -1 none
I_BOSS_STATE = 9
I_BOSS_X = 10
I_BOSS_Y = 11
I_BOSS_DIR = 12
I_P_HP = 13
I_P_SUPER = 14
I_P_X = 15
I_P_Y = 16
I_P_GROUNDED = 17
I_P_DASHING = 18
I_P_PARRYING = 19
I_P_DUCKING = 20
I_P_VULNERABLE = 21
I_GLOBAL_SPEED = 22
I_N_HAZ = 23

HAZ_ENEMY, HAZ_PROJECTILE, HAZ_PARRY = 1, 2, 3
HAZ_OWN_PARRY = 4  # the player's own shot that can be parried now (Crackshot EX), harmless (plugin >= 0.3.3)

# Extension block (plugin >= 0.3)
I_STAGE_NAME = EXT + 0    # state-name enum of the boss state, -1 unknown
I_STAGE_INDEX = EXT + 1
I_STAGE_ORD = EXT + 2     # named boss stage: 0 first, 1 second, ...
I_N_STAGES = EXT + 3
I_SCENE = EXT + 4         # Scenes enum: Goopy 22, Saltbaker 78
I_MODE = EXT + 5          # 0 Simple, 1 Regular, 2 Expert
I_P_HP_MAX = EXT + 6
I_P_CHALICE = EXT + 7
I_P_DJUMPED = EXT + 8     # Chalice used her double jump
I_P_ROLLING = EXT + 9     # Chalice duck-dash (roll)
I_N_SOLID = EXT + 10
I_N_TARGET = EXT + 11
I_SKIP_FAILED = EXT + 12  # last RESET could not reach the requested stage
I_P_INPUT = EXT + 13      # the game accepts player input now (plugin >= 0.3.1)
I_N_PARRIES = EXT + 14    # parries so far this fight, Level.ScoringData.numParries (plugin >= 0.3.3)
I_SUPER_USED = EXT + 15   # Level.ScoringData.superMeterUsed (plugin >= 0.3.3)

# Solid kinds: x, y, w, h, kind
SOLID_GROUND, SOLID_WALL, SOLID_CEILING, SOLID_PLATFORM, SOLID_DROP_PLATFORM = 1, 2, 3, 4, 5

SCENE_GOOPY, SCENE_SALTBAKER = 22, 78

DEFAULT_PORT = 50555

# Shared memory channel (plugin/CupheadRLBridge/SharedMem.cs), named f"CupheadRL_{port}"
SHM_MAGIC = 0x52434850
SHM_OFF_REQSEQ, SHM_OFF_RESPSEQ, SHM_OFF_REQ, SHM_OFF_RESP = 4, 8, 16, 32
SHM_SIZE = 32 + 8 + 4 * 1024
