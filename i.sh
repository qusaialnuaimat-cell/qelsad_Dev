python3 - << 'PYEOF'
content = open("docker-compose.yml").read()

# For every service that uses Celery (beat, worker, api, migrate),
# add CELERY_RESULT_BACKEND to the environment block if not already there.
# This guarantees the Docker service name 'redis' is used, not 'localhost'.

REDIS_OVERRIDES = {
    "beat": [
        ("REDIS_URL: redis://redis:6379/0", None),
        ("CELERY_BROKER_URL: redis://redis:6379/0", None),
        ("CELERY_RESULT_BACKEND: redis://redis:6379/1", None),
    ],
    "worker": [
        ("REDIS_URL: redis://redis:6379/0", None),
        ("CELERY_BROKER_URL: redis://redis:6379/0", None),
        ("CELERY_RESULT_BACKEND: redis://redis:6379/1", None),
    ],
    "api": [
        ("REDIS_URL: redis://redis:6379/0", None),
        ("CELERY_BROKER_URL: redis://redis:6379/0", None),
        ("CELERY_RESULT_BACKEND: redis://redis:6379/1", None),
    ],
    "migrate": [
        ("DB_HOST: postgres", None),
        ("DB_PORT: \"5432\"", None),
    ],
}

import re

def inject_env(content, service_name, keys_and_vals):
    """Add missing environment entries into a service's environment block."""
    # Find the service block
    pattern = rf'(  {service_name}:\n(?:    [^\n]*\n)*?    environment:\n)((?:      [^\n]*\n)*)'
    
    def replacer(m):
        block = m.group(2)
        for key_line, _ in keys_and_vals:
            key = key_line.split(":")[0].strip()
            if key not in block:
                block += f"      {key_line}\n"
        return m.group(1) + block
    
    new_content = re.sub(pattern, replacer, content)
    return new_content

for svc, overrides in REDIS_OVERRIDES.items():
    new_content = inject_env(content, svc, overrides)
    if new_content != content:
        print(f"✅ {svc}: environment entries ensured")
        content = new_content
    else:
        print(f"ℹ {svc}: no changes needed (already present or service pattern not matched)")

open("docker-compose.yml", "w").write(content)
PYEOF