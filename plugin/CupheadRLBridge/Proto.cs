// Wire protocol shared with python/cuphead_rl/protocol.py. Keep the two in sync.
//
// Request  (16 bytes, little-endian): int32 cmd, int32 arg0, int32 arg1, float32 argf
// Response: int32 status, int32 n, float32[n] observation
//
// The game runs in lockstep: after answering STEP/RESET the plugin blocks the Unity main
// thread until the next command arrives, so the game never advances without the agent.
public static class Proto
{
    public const int CMD_STEP = 1;     // arg0 = action bitmask, arg1 = frames to advance (>= 1)
    public const int CMD_RESET = 2;    // reload the current boss fight (Goopy if none was seen yet) and reply when it runs.
                                       // arg0 = start stage (0 = from the start; k = skip k named boss stages with the
                                       // game's own DealDamageToNextNamedState, invincible while skipping),
                                       // arg1 = player HP override (0 = game default), argf = seconds to let each
                                       // stage transition settle after a skip (<= 0: default 10 s).
                                       // v0.3.11: stage = arg0 bits 0-7; bit 8 = live: no settle after the
                                       // last skip, the reset ends the moment the requested stage begins
    public const int CMD_CONFIG = 3;   // arg0 bit0 = render, bit1 = mute, bit2 = hide UI, bit3 = demo overlay (v0.3.3); arg1 = fps cap; argf = speed
    public const int CMD_OBSERVE = 4;  // reply with the current observation, no frames advance
    public const int CMD_RELEASE = 5;  // give control back to the keyboard and close the connection
    public const int CMD_DUMP = 6;     // write every active collider to the BepInEx log (debugging)
    public const int CMD_USE_SHM = 7;  // reply over TCP, then serve all further commands via shared memory
    public const int CMD_HUMAN_STEP = 8; // arg1 = frames; the human plays (input not overridden); the reply
                                         // carries one extra float: the human's action mask over those frames
    public const int CMD_ENTER = 9;    // v0.3.12: from a menu into the Saltbaker fight; arg0 = save slot 0-2, arg1 = difficulty
                                       // (0 Simple, 1 Regular, 2 Expert); replies once the fight runs (error if the DLC is unavailable)

    public const int STATUS_OK = 0;
    public const int STATUS_ERROR = 1;

    // Action bits
    public const int A_LEFT = 1, A_RIGHT = 2, A_UP = 4, A_DOWN = 8;
    public const int A_JUMP = 16, A_SHOOT = 32, A_DASH = 64, A_SUPER = 128, A_LOCK = 256;

    // Observation layout: HEADER scalars, then MAX_HAZ hazards of HAZ_DIM floats each, then (v0.3) the
    // extension block, solids and targets. The first EXT floats are laid out exactly as in v0.2.
    public const int HEADER = 24, MAX_HAZ = 16, HAZ_DIM = 6;
    public const int EXT = HEADER + MAX_HAZ * HAZ_DIM;  // 120
    public const int EXT_LEN = 16;
    public const int SOLID0 = EXT + EXT_LEN, MAX_SOLID = 12, SOLID_DIM = 5;
    public const int TARGET0 = SOLID0 + MAX_SOLID * SOLID_DIM, MAX_TARGET = 6, TARGET_DIM = 4;
    // v0.3.6 tail: the player's own collider (bounds centre x, y and size w, h; zeros if none), then one id
    // per hazard slot that stays the same while that collider exists (1..8388607, exact as a float; 0 = empty)
    public const int PBOX0 = TARGET0 + MAX_TARGET * TARGET_DIM;  // 220
    public const int HAZ_ID0 = PBOX0 + 4;                        // 224
    public const int OBS_LEN_V036 = HAZ_ID0 + MAX_HAZ;           // 240
    // v0.3.7 tail: Saltbaker stage-2 turret damage (TurretStats.cs), zeros in other fights
    public const int TURRET0 = OBS_LEN_V036;                     // 240
    public const int I_TURRET_UNPAID = TURRET0;      // damage on the turrets' current lives, not yet passed to the boss
    public const int I_TURRET_PAID = TURRET0 + 1;    // boss HP taken by turret deaths this fight
    public const int I_TURRET_KILLS = TURRET0 + 2;   // turret deaths paid to the boss this fight
    public const int I_TURRET_HP = TURRET0 + 3;      // a turret's full health (0 until one is hit)
    public const int OBS_LEN_V037 = TURRET0 + 4;                 // 244
    // v0.3.8 tail (SaltState.cs): the pit (any level), then Saltbaker state that is no box; zeros if absent
    public const int SALT0 = OBS_LEN_V037;                       // 244
    public const int I_PIT_ON = SALT0;               // 1 if the level has a pit (LevelPit)
    public const int I_PIT_Y = SALT0 + 1;            // its line: the player is hurt when I_P_FEET_Y drops below it
    public const int I_P_FEET_Y = SALT0 + 2;         // the player's transform y (what the pit compares)
    public const int I_CAM_X = SALT0 + 3;            // level camera position
    public const int I_CAM_Y = SALT0 + 4;
    public const int NEXT_ATTACK0 = SALT0 + 5, N_NEXT_ATTACK = 4;  // SaltbakerLevelSaltbaker.timeToNextAttack[0..3]
    public const int I_TURRET_NEXT = SALT0 + 9;      // turretIndex: the next turret to fire
    public const int I_TURRET_DIR = SALT0 + 10;      // turretFiringDir
    public const int I_BOSS_ON_LEFT = SALT0 + 11;
    public const int I_PHASE2_STARTED = SALT0 + 12;
    public const int I_PHASE2_HP_PRED = SALT0 + 13;  // phaseTwoHPPrediction
    public const int TURRET_ST0 = SALT0 + 14, TURRET_ST_DIM = 4;   // 4 turrets: activated, health, shoots pink, x
    public const int I_BOUNCER_DEAD = SALT0 + 30;    // stage 3
    public const int I_PILLAR_TIMER = SALT0 + 31;    // stage 4: SaltbakerLevelPillarHandler.phaseTimer
    public const int I_SUPPRESS_CENTER = SALT0 + 32; // stage 4: suppressCenterPlatforms
    public const int I_HEART_DX = SALT0 + 33;        // stage 4 dark heart: direction, speed, moving
    public const int I_HEART_DY = SALT0 + 34;
    public const int I_HEART_SPEED = SALT0 + 35;
    public const int I_HEART_MOVING = SALT0 + 36;
    public const int I_Y_SCROLL = SALT0 + 37;        // SaltbakerLevel.yScrollPos
    public const int I_CRACK_ON = SALT0 + 38;        // SaltbakerLevel.crackOn
    public const int OBS_LEN = SALT0 + 39;                       // 283

    public const int I_FRAME = 0;          // frames since the fight started (after reset)
    public const int I_LEVEL_TIME = 1;     // Level.LevelTime, seconds
    public const int I_STARTED = 2;
    public const int I_ENDING = 3;         // level is ending (death or knockout)
    public const int I_WON = 4;
    public const int I_DEAD = 5;
    public const int I_BOSS_HP = 6;
    public const int I_BOSS_HP_MAX = 7;
    public const int I_BOSS_PHASE = 8;     // 0 small slime, 1 big slime, 2 tombstone, -1 none
    public const int I_BOSS_STATE = 9;     // state enum of the active boss part
    public const int I_BOSS_X = 10;
    public const int I_BOSS_Y = 11;
    public const int I_BOSS_DIR = 12;      // facing / moving direction enum
    public const int I_P_HP = 13;
    public const int I_P_SUPER = 14;
    public const int I_P_X = 15;
    public const int I_P_Y = 16;
    public const int I_P_GROUNDED = 17;
    public const int I_P_DASHING = 18;
    public const int I_P_PARRYING = 19;
    public const int I_P_DUCKING = 20;
    public const int I_P_VULNERABLE = 21;  // 0 while invincible (i-frames)
    public const int I_GLOBAL_SPEED = 22;  // 0 during hit-pause / super freeze
    public const int I_N_HAZ = 23;         // hazards found before truncation to MAX_HAZ

    // Hazard: x, y (bounds centre), w, h, type (1 Enemy, 2 EnemyProjectile, 3 Parry), parryable

    // Extension block (any boss with a LevelProperties "properties" field)
    public const int I_STAGE_NAME = EXT + 0;   // state-name enum of the current boss state (-1 unknown)
    public const int I_STAGE_INDEX = EXT + 1;  // index into the boss's state list
    public const int I_STAGE_ORD = EXT + 2;    // named stage: 0 first, 1 second, ... ("Generic" states don't count)
    public const int I_N_STAGES = EXT + 3;     // number of named stages of this boss
    public const int I_SCENE = EXT + 4;        // Scenes enum of the level (Goopy 22, Saltbaker 78)
    public const int I_MODE = EXT + 5;         // 0 Simple, 1 Regular, 2 Expert
    public const int I_P_HP_MAX = EXT + 6;
    public const int I_P_CHALICE = EXT + 7;    // playing as Ms. Chalice
    public const int I_P_DJUMPED = EXT + 8;    // Chalice has used her double jump
    public const int I_P_ROLLING = EXT + 9;    // Chalice duck-dash (roll) in progress
    public const int I_N_SOLID = EXT + 10;     // solids found before truncation
    public const int I_N_TARGET = EXT + 11;    // targets found before truncation
    public const int I_SKIP_FAILED = EXT + 12; // 1 if the last RESET could not reach the requested stage
    public const int I_P_INPUT = EXT + 13;     // the game currently accepts player input (LevelPlayerMotor.allowInput)
    public const int I_N_PARRIES = EXT + 14;   // Level.ScoringData.numParries: parries so far this fight (v0.3.3)
    public const int I_SUPER_USED = EXT + 15;  // Level.ScoringData.superMeterUsed (v0.3.3)

    // Solid (nearest first by distance from the player to the bounds): x, y (centre), w, h,
    //   kind (1 Ground, 2 Wall, 3 Ceiling, 4 platform, 5 platform you can drop through).
    //   Found by tag or by the Bounds_Ground / Bounds_Walls / Bounds_Ceiling layers (Saltbaker's
    //   stage-4 platforms are untagged triggers on Bounds_Ground).
    // Hazards (v0.3.1) also include untagged colliders with a BasicDamageDealingObject (Saltbaker's pillars).
    // Hazard type 4 (v0.3.3): the player's own projectile that can be parried right now (Crackshot's EX shot:
    //   parried, it flies at the boss). Harmless to touch; listed so a policy can learn to parry it.
    // Target (something with an enemy DamageReceiver, nearest centre first): x, y, w, h
}
