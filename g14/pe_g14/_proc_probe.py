import psutil, time, json
now = time.time()
tasks = []
for p in psutil.process_iter(['pid','ppid','name','cmdline','memory_info','cpu_times','create_time']):
    try:
        if p.info['name'] not in ('python.exe','python3.exe'): continue
        cmd = ' '.join(p.info['cmdline'] or [])[:160]
        tasks.append({'pid': p.info['pid'], 'ppid': p.info['ppid'],
                      'rss_mb': round(p.info['memory_info'].rss/1e6,1),
                      'cpu_s': round(p.info['cpu_times'].user + p.info['cpu_times'].system,1),
                      'age_s': round(now - p.info['create_time'],0), 'cmd': cmd})
    except psutil.Error:
        pass
tasks.sort(key=lambda t: -t['cpu_s'])
print(json.dumps(tasks, indent=1)[:4000])
