import subprocess
import pandas as pd
import sys
import time
import re
import os
import traceback
from pathlib import Path
from openai import AzureOpenAI

# === CONFIGURATION ===
# Set Azure OpenAI configuration
os.environ["AZURE_OPENAI_ENDPOINT"] = "https://azure-api-zixin.openai.azure.com/"
os.environ["AZURE_OPENAI_API_VERSION"] = "2024-12-01-preview"
DEPLOYMENT_NAME = "gpt-4.1" 

# === LOGGING SETUP ===
log_path = Path("/data1/tlc/Zixin/pipeline_output2/RNA/run.log")
log_path.parent.mkdir(parents=True, exist_ok=True)

# Create a custom logger that writes to both file and console
class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", buffering=1)
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()

# Set up dual logging
dual_logger = DualLogger(log_path)
sys.stdout = dual_logger
sys.stderr = dual_logger

print("="*60)
print("🚀 Starting RNA Alignment + Expression Pipeline")
print(f"📝 Log file: {log_path}")
print(f"🔧 Azure OpenAI Deployment: {DEPLOYMENT_NAME}")
print(f"📍 Endpoint: {os.environ['AZURE_OPENAI_ENDPOINT']}")
print("="*60)

# === LLM AGENT ===
class LLMHelperAgent:
    def __init__(self, model="gpt-4.1"):
        try:
            self.client = AzureOpenAI(
                api_version=os.environ["AZURE_OPENAI_API_VERSION"],
                azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_key=os.environ["AZURE_OPENAI_API_KEY"]
            )
            self.model = model
            print(f"✅ LLM Agent initialized with model: {model}")
        except Exception as e:
            print(f"❌ Failed to initialize LLM Agent: {e}")
            raise

    def ask(self, prompt, max_retries=3):
        """Ask the LLM with proper error handling and retries"""
        # Limit prompt size to avoid token limits
        if len(prompt) > 6000:
            prompt = prompt[:6000] + "\n[... truncated for length ...]"
        
        for attempt in range(max_retries):
            try:
                print(f"🤖 Calling LLM (attempt {attempt + 1}/{max_retries})...")
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are a world-class expert in immuno-oncology and RNA-based neoantigen vaccine design. Be concise in your responses."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_completion_tokens=1000  # Use correct parameter name
                )
                
                result = response.choices[0].message.content
                print(f"✅ LLM response received (length: {len(result)} chars)")
                return result
                
            except Exception as e:
                print(f"⚠️ LLM attempt {attempt + 1} failed: {str(e)}")
                if attempt < max_retries - 1:
                    wait_time = 2 ** min(attempt, 6)
                    print(f"⏳ Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"❌ LLM failed after {max_retries} retries")
                    traceback.print_exc()
                    
        return "❌ LLM failed after retries. Using default parameters."


# === PI AGENT ===
class PIAgent:
    def __init__(self, llm_agent, log_file):
        self.llm = llm_agent
        self.log_file = log_file

    def log_response(self, prompt, response):
        """Log LLM prompts and responses"""
        try:
            with open(self.log_file, "a") as f:
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"\n{'='*60}\n")
                f.write(f"TIMESTAMP: {timestamp}\n")
                f.write(f"PROMPT:\n{prompt[:2000]}...\n\n")  # Limit logged prompt size
                f.write(f"RESPONSE:\n{response}\n")
                f.write(f"{'='*60}\n\n")
        except Exception as e:
            print(f"⚠️ Failed to log response: {e}")

    def analyze_summary(self, summary_text, num_selected):
        """Analyze the isoform selection summary with the LLM"""
        prompt = (
            "You are reviewing transcript isoform expression data from a tumor RNA-seq sample.\n"
            "We have selected isoforms using a TPM threshold from RNA-seq data.\n\n"
            "SUMMARY:\n"
            f"{summary_text}\n\n"
            f"Number of selected isoforms: {num_selected}\n\n"
            "ASSESSMENT NEEDED:\n"
            "1. Does the TPM distribution and selected count make biological sense?\n"
            "2. Is this appropriate for neoantigen discovery?\n"
            "3. Should we adjust the threshold?\n\n"
            "RESPONSE FORMAT (IMPORTANT - start with one of these):\n"
            "- 'APPROVED' if the selection is good\n"
            "- 'SET THRESHOLD: X' (X = number) for new threshold\n"
            "- 'RERUN RSEM' if quantification should be redone\n\n"
            "After your decision, provide a brief (2-3 sentence) explanation."
        )
        
        response = self.llm.ask(prompt)
        self.log_response(prompt, response)
        return response

    def select_isoforms(self, df, threshold):
        """Select isoforms above TPM threshold"""
        expressed = df[df["TPM"] >= threshold]
        return expressed

    def get_summary(self, df, expressed, threshold):
        """Generate summary statistics for isoform selection"""
        # Calculate percentiles for better context
        percentiles = df["TPM"].quantile([0.25, 0.5, 0.75, 0.90, 0.95, 0.99])
        
        summary = (
            f"ISOFORM EXPRESSION SUMMARY:\n"
            f"{'='*40}\n"
            f"Total isoforms analyzed: {len(df):,}\n"
            f"TPM threshold used: {threshold}\n"
            f"Isoforms selected (TPM ≥ {threshold}): {len(expressed):,}\n"
            f"Percentage selected: {100*len(expressed)/len(df):.1f}%\n"
            f"\nTPM DISTRIBUTION:\n"
            f"- Min: {df['TPM'].min():.3f}\n"
            f"- 25th percentile: {percentiles[0.25]:.3f}\n"
            f"- Median: {percentiles[0.5]:.3f}\n"
            f"- 75th percentile: {percentiles[0.75]:.3f}\n"
            f"- 90th percentile: {percentiles[0.90]:.3f}\n"
            f"- 95th percentile: {percentiles[0.95]:.3f}\n"
            f"- 99th percentile: {percentiles[0.99]:.3f}\n"
            f"- Max: {df['TPM'].max():.3f}\n"
            f"\nCOUNTS BY TPM RANGE:\n"
            f"- TPM = 0: {(df['TPM'] == 0).sum():,}\n"
            f"- 0 < TPM < 0.1: {((df['TPM'] > 0) & (df['TPM'] < 0.1)).sum():,}\n"
            f"- 0.1 ≤ TPM < 1: {((df['TPM'] >= 0.1) & (df['TPM'] < 1)).sum():,}\n"
            f"- 1 ≤ TPM < 10: {((df['TPM'] >= 1) & (df['TPM'] < 10)).sum():,}\n"
            f"- TPM ≥ 10: {(df['TPM'] >= 10).sum():,}\n"
            f"- TPM ≥ 100: {(df['TPM'] >= 100).sum():,}\n"
        )
        return summary


# === RNA ALIGNMENT + RSEM QUANTIFICATION AGENT ===
class TranscriptomicistAgent:
    def __init__(self, sample, r1, r2, star_index, rsem_ref, gtf):
        self.sample = sample
        self.r1 = r1
        self.r2 = r2
        self.star_index = star_index
        self.rsem_ref = rsem_ref
        self.gtf = gtf
        self.output_dir = Path("/data1/tlc/Zixin/pipeline_output2/RNA")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.gpt_log_file = self.output_dir / f"{self.sample}_gpt_isoform.log"
        self.llm = LLMHelperAgent(model=DEPLOYMENT_NAME)
        self.pi = PIAgent(self.llm, self.gpt_log_file)
        self.default_threshold = 1.0
        self.max_iterations = 5  # Prevent infinite loops

    def check_files_exist(self):
        """Check if all required input files exist"""
        files = [
            ("R1 FASTQ", self.r1),
            ("R2 FASTQ", self.r2),
            ("GTF annotation", self.gtf),
            ("STAR index", self.star_index),
            ("RSEM reference", self.rsem_ref + ".grp"),
        ]
        
        print("\n📁 Checking input files...")
        all_exist = True
        for name, path in files:
            if not Path(path).exists():
                print(f"  ❌ {name} not found: {path}")
                all_exist = False
            else:
                print(f"  ✅ {name}: {path}")
        
        return all_exist

    def run_star(self):
        """Run STAR alignment"""
        cmd = [
            "STAR", 
            "--runThreadN", "8",
            "--genomeDir", str(self.star_index),
            "--readFilesIn", str(self.r1), str(self.r2),
            "--readFilesCommand", "zcat",
            "--outSAMtype", "BAM", "SortedByCoordinate",
            "--outFileNamePrefix", str(self.output_dir / f"{self.sample}_"),
            "--quantMode", "TranscriptomeSAM",
            "--sjdbGTFfile", str(self.gtf),
            "--limitBAMsortRAM", "100000000000",
        ]
        
        print(f"\n🚀 Running STAR alignment...")
        print(f"   Command: {' '.join(cmd[:4])}...")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("✅ STAR alignment completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ STAR failed with error:\n{e.stderr}")
            raise
        
        return self.output_dir / f"{self.sample}_Aligned.toTranscriptome.out.bam"

    def run_rsem(self, bam):
        """Run RSEM quantification"""
        cmd = [
            "/data1/tlc/Zixin/RSEM/rsem-calculate-expression",
            "--alignments", 
            "--paired-end", 
            "--estimate-rspd",
            "--output-genome-bam", 
            "--strandedness", "none",
            "-p", "4",
            str(bam), 
            str(self.rsem_ref), 
            str(self.output_dir / self.sample),
        ]
        
        print(f"\n🚀 Running RSEM quantification...")
        print(f"   Output prefix: {self.output_dir / self.sample}")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print("✅ RSEM quantification completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"❌ RSEM failed with error:\n{e.stderr}")
            raise

    def process_isoforms(self, threshold):
        """Process isoform results and select expressed transcripts"""
        isoform_file = self.output_dir / f"{self.sample}.isoforms.results"
        
        if not isoform_file.exists():
            print(f"❌ Isoforms file not found: {isoform_file}")
            return None

        print(f"\n📊 Processing isoforms with TPM threshold: {threshold}")
        
        # Read isoforms data
        df = pd.read_csv(isoform_file, sep="\t")
        
        # Check required columns
        if "TPM" not in df.columns or "transcript_id" not in df.columns:
            print("❌ Required columns (TPM, transcript_id) missing in isoforms.results")
            print(f"   Available columns: {', '.join(df.columns)}")
            return None

        # Select expressed isoforms
        expressed = self.pi.select_isoforms(df, threshold)
        
        # Generate summary
        summary = self.pi.get_summary(df, expressed, threshold)
        print(summary)
        
        # Write summary to file
        summary_file = self.output_dir / f"{self.sample}_isoform_summary.txt"
        with open(summary_file, "w") as f:
            f.write(summary)
            f.write(f"\nThreshold used: {threshold}\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        return df, expressed, summary

    def run(self):
        """Main pipeline execution"""
        start_time = time.time()
        
        print(f"\n{'='*60}")
        print(f"🧬 Processing sample: {self.sample}")
        print(f"{'='*60}")
        
        # Check input files
        if not self.check_files_exist():
            print("❌ Missing required input files. Exiting.")
            return None

        # Run STAR alignment
        try:
            bam = self.run_star()
        except Exception as e:
            print(f"❌ STAR alignment failed: {e}")
            return None

        # Run RSEM quantification
        try:
            self.run_rsem(bam)
        except Exception as e:
            print(f"❌ RSEM quantification failed: {e}")
            return None

        # Process isoforms with LLM feedback
        threshold = self.default_threshold
        iteration = 0
        rsem_runs = 0
        max_rsem_runs = 2  # Limit RSEM reruns
        
        while iteration < self.max_iterations:
            iteration += 1
            print(f"\n{'='*40}")
            print(f"📈 Iteration {iteration}: Processing with TPM threshold = {threshold}")
            
            result = self.process_isoforms(threshold)
            if result is None:
                print("❌ Failed to process isoforms")
                return None
            
            df, expressed, summary = result
            num_selected = len(expressed)
            
            # Decision logic
            print(f"\n🤔 Evaluating selection: {num_selected:,} isoforms selected")
            
            # Check if selection needs LLM review
            if num_selected < 1000 or num_selected > 30000:
                print("⚠️ Unusual number of selected isoforms. Consulting LLM...")
                
                gpt_response = self.pi.analyze_summary(summary, num_selected)
                print(f"🤖 LLM Response: {gpt_response[:200]}...")
                
                # Parse LLM response
                if "APPROVED" in gpt_response.upper()[:50]:
                    print("✅ LLM approved the selection")
                    break
                    
                elif "RERUN RSEM" in gpt_response.upper()[:50] and rsem_runs < max_rsem_runs:
                    print("🔁 LLM requested RSEM rerun...")
                    rsem_runs += 1
                    self.run_rsem(bam)
                    continue
                    
                else:
                    # Check for new threshold
                    match = re.search(r"SET THRESHOLD[: ]+([0-9]*\.?[0-9]+)", gpt_response.upper())
                    if match:
                        new_threshold = float(match.group(1))
                        if 0.01 <= new_threshold <= 100:  # Sanity check
                            threshold = new_threshold
                            print(f"🔧 Adjusting TPM threshold to {threshold}")
                            continue
                        else:
                            print(f"⚠️ Invalid threshold {new_threshold}, using default")
                            break
                    else:
                        print("ℹ️ No clear instruction from LLM, using current selection")
                        break
            else:
                print(f"✅ Selection looks reasonable ({num_selected:,} isoforms)")
                break
        
        # Save final results
        final_output = self.output_dir / f"{self.sample}_selected_isoforms.tsv"
        expressed[["transcript_id", "TPM"]].to_csv(final_output, sep="\t", index=False)
        
        # Print final statistics
        elapsed_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"🎯 PIPELINE COMPLETED SUCCESSFULLY")
        print(f"{'='*60}")
        print(f"📊 Final Statistics:")
        print(f"   - Total isoforms: {len(df):,}")
        print(f"   - Selected isoforms: {len(expressed):,}")
        print(f"   - Final TPM threshold: {threshold}")
        print(f"   - Output file: {final_output}")
        print(f"   - Runtime: {elapsed_time:.1f} seconds")
        print(f"{'='*60}\n")
        
        return final_output


# === MAIN EXECUTION ===
if __name__ == "__main__":
    try:
        # Initialize the agent
        agent = TranscriptomicistAgent(
            sample="tumor_TESLA_3",
            r1="/data1/tlc/Zixin/data/TESLA_3_1.fastq.gz",
            r2="/data1/tlc/Zixin/data/TESLA_3_2.fastq.gz",
            star_index="/data1/tlc/Zixin/reference/star_index_GRCh38",
            rsem_ref="/data1/tlc/Zixin/reference/rsem_reference_GRCh38/rsem_reference_GRCh38_chr",
            gtf="/data1/tlc/Zixin/reference/gencode.v44.annotation.gtf",
        )
        
        # Run the pipeline
        result = agent.run()
        
        if result:
            print("✅ Pipeline completed successfully!")
        else:
            print("❌ Pipeline failed!")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        # Close the logger
        if 'dual_logger' in locals():
            dual_logger.close()



# export HOME=/data1/tlc
# conda activate ragent
# export AZURE_OPENAI_ENDPOINT="https://azure-api-zixin.openai.azure.com/"
# export AZURE_OPENAI_API_VERSION="2024-12-01-preview"
# nohup python /data1/tlc/Zixin/mRNAVaccinationAgent_RNAAlignment_LLM.py > /data1/tlc/Zixin/pipeline_output2/RNA/run.log 2>&1 &
# tail -f /data1/tlc/Zixin/pipeline_output2/RNA/run.log
# ps aux | grep STAR
# ps aux | grep rsem-
# top
