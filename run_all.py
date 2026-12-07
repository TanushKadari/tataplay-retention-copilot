"""Run the entire reproducible capstone pipeline from raw synthetic data to final briefs."""
import subprocess,sys

def main():
    """Execute each project stage in dependency order and stop on the first failure."""
    for script in ['generate_data.py','part_a.py','part_b.py','part_c.py','part_d.py','copilot.py']:
        print(f'\n===== {script} =====',flush=True)
        subprocess.run([sys.executable,script],check=True)
if __name__=='__main__': main()
