import numpy as np, threading, os
import official_pi05, official_gr00t
from policy.common.wave01 import WaveClient, ARM_JOINTS, HAND_JOINTS, service_metadata
from policy.common.transport import make_server

for spec in (official_pi05.SPEC, official_gr00t.SPEC):

    def infer(data):
        assert len(data["state"]) == 29 and data["first"]
        return {"actions": np.zeros((25, 29)).tolist(), "model_inference_s": 0.01}

    server = make_server(
        "127.0.0.1",
        0,
        infer,
        service_metadata(spec, list(ARM_JOINTS + HAND_JOINTS), "test"),
    )
    os.environ[spec.endpoint_env] = f"http://127.0.0.1:{server.server_port}"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        q = WaveClient(spec)
        im = np.zeros((4, 4, 3), dtype=np.uint8)
        r = q.predict(
            dict(
                control_hz=20,
                episode_seed=42,
                episode_id="test",
                instruction="test",
                main_rgb=im,
                wrist_rgbs={"arm": im},
                robots={
                    "arm": dict(
                        joint_names=ARM_JOINTS,
                        positions=[0.0] * 7,
                        hand_joint_limits_rad=[[-1, 1]] * 22,
                        state=dict(
                            profile="fr3_sharpa",
                            hand_joint_names=HAND_JOINTS,
                            hand_joint_pos=[0.0] * 22,
                        ),
                    )
                },
            )
        )
        assert r["arm"].shape == (8, 29)
        print(spec.name, "ok")
    finally:
        server.shutdown()
        server.server_close()
        t.join()
