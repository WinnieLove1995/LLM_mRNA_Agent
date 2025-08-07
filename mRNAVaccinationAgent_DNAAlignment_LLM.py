import os
import subprocess
import openai
from openai import AzureOpenAI
import urllib.request
from pathlib import Path
from typing import Optional

class GenomicistAgent:
    def __init__(self, reference_fasta: str, api_key: str, output_dir: str = "pipeline_output/genomicist"):
        self.reference = Path(reference_fasta)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.picard_jar = Path("/data1/tlc/picard.jar")
        self.ensure_picard_downloaded()
        self.client = AzureOpenAI(
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"]
        )
        self.default_cmd = ["bwa", "mem", str(self.reference)]
        self.alignment_params = self.default_cmd.copy()
        self.api_key = api_key

    def ensure_picard_downloaded(self):
        if not self.picard_jar.exists():
            url = "https://github.com/broadinstitute/picard/releases/latest/download/picard.jar"
            urllib.request.urlretrieve(url, self.picard_jar)

    def align_fastqs(self, r1: str, r2: str, sample_id: str) -> Optional[str]:
        sam_path = self.output_dir / f"{sample_id}.sam"
        bam_path = self.output_dir / f"{sample_id}.sorted.bam"
        stderr_path = self.output_dir / f"{sample_id}_bwa_stderr.txt"

        with open(sam_path, "w") as sam_out, open(stderr_path, "w") as err_out:
            proc = subprocess.run(self.alignment_params + [r1, r2], stdout=sam_out, stderr=err_out)

        if proc.returncode != 0:
            print(f"❌ BWA failed for {sample_id}, see {stderr_path}")
            return None

        view_cmd = ["samtools", "view", "-bS", str(sam_path)]
        sort_cmd = ["samtools", "sort", "-o", str(bam_path)]
        view_proc = subprocess.Popen(view_cmd, stdout=subprocess.PIPE)
        subprocess.run(sort_cmd, stdin=view_proc.stdout, check=True)
        view_proc.stdout.close()
        subprocess.run(["samtools", "index", str(bam_path)], check=True)
        return str(bam_path)

    def align_fastqs_with_llm_qc(self, r1: str, r2: str, sample_id: str, pi_agent, max_retries=1) -> Optional[str]:
        sam_path = self.output_dir / f"{sample_id}.sam"
        bam_path = self.output_dir / f"{sample_id}.sorted.bam"
        stderr_path = self.output_dir / f"{sample_id}_bwa_stderr.txt"
        params = self.alignment_params.copy()
        for attempt in range(max_retries + 1):
            print(f"\n🚀 Running BWA MEM for {sample_id} (attempt {attempt+1})...")
            with open(sam_path, "w") as sam_out, open(stderr_path, "w") as err_out:
                proc = subprocess.run(params + [r1, r2], stdout=sam_out, stderr=err_out)
            if proc.returncode != 0:
                with open(stderr_path) as f:
                    bwa_stderr = f.read()
                print(f"❌ BWA failed for {sample_id}, sending error log to LLM...")
                qc_decision, suggestion = pi_agent.llm_bam_qc(flagstat=None, stats=None, bwa_stderr=bwa_stderr)
            else:
                # Convert SAM to sorted BAM
                view_cmd = ["samtools", "view", "-bS", str(sam_path)]
                sort_cmd = ["samtools", "sort", "-o", str(bam_path)]
                view_proc = subprocess.Popen(view_cmd, stdout=subprocess.PIPE)
                subprocess.run(sort_cmd, stdin=view_proc.stdout, check=True)
                view_proc.stdout.close()
                subprocess.run(["samtools", "index", str(bam_path)], check=True)
                # QC: flagstat and stats
                flagstat = subprocess.check_output(["samtools", "flagstat", str(bam_path)]).decode()
                stats = subprocess.check_output(["samtools", "stats", str(bam_path)]).decode()
                print(f"🔬 Sending BAM QC metrics to LLM for {sample_id}...")
                qc_decision, suggestion = pi_agent.llm_bam_qc(flagstat=flagstat, stats=stats, bwa_stderr=None)
            if qc_decision == "PROCEED":
                print(f"✅ LLM: QC passed for {sample_id}, proceeding.")
                return str(bam_path)
            elif qc_decision == "RERUN" and attempt < max_retries:
                print(f"🔁 LLM: QC failed, rerunning {sample_id} with new parameters: {suggestion}")
                # Parse new parameters (very basic: expects suggestion is a string of params)
                params = ["bwa", "mem"] + suggestion.split() + [str(self.reference)]
                continue
            elif qc_decision == "FLAG":
                print(f"🚩 LLM: QC failed for {sample_id}, flagging user. Reason: {suggestion}")
                return None
            else:
                print(f"❌ LLM: Unrecognized or repeated QC failure for {sample_id}. Manual review needed.")
                return None
        return None

    def fix_read_groups(self, bam_path: str, sample_name: str) -> str:
        fixed_bam = self.output_dir / f"{sample_name}.rg.bam"
        subprocess.run([
            "samtools", "addreplacerg", "-r", f"ID:{sample_name}",
            "-r", "LB:lib1", "-r", "PL:ILLUMINA", "-r", "PU:unit1",
            "-r", f"SM:{sample_name}", "-o", str(fixed_bam), bam_path
        ], check=True)
        subprocess.run(["samtools", "index", str(fixed_bam)], check=True)
        return str(fixed_bam)

    def run_mutation_calling(self, tumor_bam: str, normal_bam: str, bed_file: str, pi_agent=None) -> str:
        gatk_jar = "/data1/tlc/Zixin/gatk-4.5.0.0/gatk-package-4.5.0.0-local.jar"
        raw_vcf = self.output_dir / "tumor_vs_normal_raw.vcf"
        filtered_vcf = self.output_dir / "tumor_vs_normal_filtered.vcf"
        high_conf_vcf = self.output_dir / "tumor_vs_normal_high_conf.vcf"

        # Run Mutect2
        subprocess.run([
            "java", "-jar", str(gatk_jar), "Mutect2",
            "-R", str(self.reference),
            "-I", tumor_bam, "-tumor", "tumor",
            "-I", normal_bam, "-normal", "normal",
            "-O", str(raw_vcf),
            "-L", bed_file
        ], check=True)

        # Run FilterMutectCalls
        subprocess.run([
            "java", "-jar", str(gatk_jar), "FilterMutectCalls",
            "-R", str(self.reference),
            "-V", str(raw_vcf),
            "-O", str(filtered_vcf),
            "-L", bed_file
        ], check=True)

        # Output high-confidence (PASS) VCF
        self.select_high_confidence_mutations(str(filtered_vcf), str(high_conf_vcf))
        print(f"🧬 High-confidence VCF written: {high_conf_vcf}")

        # LLM QC on high-confidence VCF
        if pi_agent is not None:
            with open(high_conf_vcf) as f:
                lines = [l for l in f if not l.startswith("##")]
            num_variants = sum(1 for l in lines if not l.startswith("#"))
            excerpt = "\n".join(lines[:100])
            prompt = (
                f"You are a genomics QC expert. Here is a filtered VCF with only PASS mutation calls from the tool Mutect2 and FilterMutectCalls.\n"
                f"Number of PASS variants: {num_variants}\n"
                f"Excerpt:\n{excerpt}\n"
                "INSTRUCTIONS:\n"
                "1. Should we proceed to downstream analysis? Respond with one of:\n"
                "   - PROCEED\n"
                "   - ADJUST_THRESHOLD (and specify new threshold)\n"
                "   - FLAG (and specify the reason)\n"
                "2. If you recommend ADJUST_THRESHOLD, specify the new threshold to use.\n"
                "3. If you recommend FLAG, explain the reason for the user.\n"
                "4. Provide a brief explanation for your decision."
            )
            response = pi_agent.llm_ask(prompt)
            first_line = response.split('\n')[0].strip().upper()
            if first_line.startswith("PROCEED"):
                print("✅ LLM: VCF QC passed, proceeding.")
            elif first_line.startswith("ADJUST_THRESHOLD"):
                # Try to extract new threshold from the response
                import re
                match = re.search(r"ADJUST_THRESHOLD[: ]+([0-9]*\.?[0-9]+)", response)
                if match:
                    new_threshold = match.group(1)
                    print(f"🔧 LLM: Adjusting filter threshold to {new_threshold} and rerunning filtering.")
                    # Rerun filtering with new threshold (simulate by re-filtering VCF)
                    self.select_high_confidence_mutations(str(filtered_vcf), str(high_conf_vcf), threshold=new_threshold)
                else:
                    print("⚠️ LLM: Could not parse new threshold, flagging user.")
                    print(response)
                    return None
            elif first_line.startswith("FLAG"):
                reason = response.partition('\n')[2].strip()
                print(f"🚩 LLM: VCF QC failed, flagging user. Reason: {reason}")
                return None
            else:
                print(f"❌ LLM: Unrecognized VCF QC response. Manual review needed.\n{response}")
                return None
        return str(high_conf_vcf)

    def select_high_confidence_mutations(self, filtered_vcf_path: str, output_path: str, threshold=None) -> None:
        with open(filtered_vcf_path) as f:
            lines = f.readlines()
        # Optionally, threshold can be used to further filter (e.g., by QUAL)
        if threshold is not None:
            try:
                threshold = float(threshold)
            except Exception:
                threshold = None
        high_conf = []
        for l in lines:
            if l.startswith("#"):
                high_conf.append(l)
            elif "\tPASS" in l:
                if threshold is not None:
                    # Try to filter by QUAL column (6th column)
                    fields = l.strip().split("\t")
                    if len(fields) > 5:
                        try:
                            qual = float(fields[5])
                            if qual >= threshold:
                                high_conf.append(l)
                        except Exception:
                            pass
                else:
                    high_conf.append(l)
        with open(output_path, "w") as f:
            f.writelines(high_conf)


class PIAgent:
    def __init__(self, api_key: str):
        self.client = AzureOpenAI(
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"]
        )

    def llm_bam_qc(self, flagstat=None, stats=None, bwa_stderr=None):
        if bwa_stderr:
            prompt = (
                "You are a genomics QC expert. BWA MEM failed with the following error log:\n"
                f"{bwa_stderr}\n"
                "INSTRUCTIONS:\n"
                "1. Should we rerun alignment? Respond with one of:\n"
                "   - RERUN (and specify new parameters)\n"
                "   - FLAG (and specify the reason)\n"
                "2. If you recommend RERUN, specify the new parameters to use.\n"
                "3. If you recommend FLAG, explain the reason for the user.\n"
                "4. Provide a brief explanation for your decision."
            )
        else:
            prompt = (
                "You are a genomics QC expert.\n"
                "Flagstat output summarizes mapping statistics (total reads, mapped reads, properly paired, duplicates, etc.).\n"
                "Stats output provides detailed alignment metrics (coverage, insert size, error rates, etc.).\n"
                "We need to use these data for accuratevariant calling. Please use these to assess alignment quality.\n"
                f"Flagstat:\n{flagstat}\n"
                f"Stats:\n{stats}\n"
                "INSTRUCTIONS:\n"
                "1. Should we proceed to variant calling? Respond with one of:\n"
                "   - PROCEED\n"
                "   - RERUN (and specify new parameters)\n"
                "   - FLAG (and specify the reason)\n"
                "2. If you recommend RERUN, specify the new parameters to use.\n"
                "3. If you recommend FLAG, explain the reason for the user.\n"
                "4. Provide a brief explanation for your decision."
            )
        response = self.client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a genomics QC expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=1.0,
            max_tokens=4096,
            top_p=1.0
        )
        content = response.choices[0].message.content.strip()
        first_line = content.split('\n')[0].strip().upper()
        if first_line.startswith("PROCEED"):
            return "PROCEED", None
        elif first_line.startswith("RERUN"):
            # Try to extract parameters from the rest of the response
            suggestion = content.partition('\n')[2].strip()
            return "RERUN", suggestion
        elif first_line.startswith("FLAG"):
            reason = content.partition('\n')[2].strip()
            return "FLAG", reason
        else:
            return "FLAG", "Unrecognized LLM response: " + content

    def llm_ask(self, prompt):
        response = self.client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a genomics QC expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=1.0,
            max_tokens=4096,
            top_p=1.0
        )
        return response.choices[0].message.content.strip()

    def select_high_confidence_mutations(self, filtered_vcf_path: str, output_path: str) -> None:
        with open(filtered_vcf_path) as f:
            lines = f.readlines()
        high_conf = [l for l in lines if l.startswith("#") or "\tPASS" in l]
        with open(output_path, "w") as f:
            f.writelines(high_conf)

    def summarize_mutations(self, vcf_path: str) -> str:
        with open(vcf_path) as f:
            lines = [l for l in f if not l.startswith("##")]
        excerpt = "\n".join(lines[:100])
        prompt = f"You are a genomics expert. Please summarize the most confident mutations in this VCF:\n{excerpt}"
        response = self.client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a genomics QC expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4,
            max_tokens=4096,
            top_p=1.0
        )
        return response.choices[0].message.content.strip()

    def run_pipeline(self, input_files: dict, genomicist):
        bam_paths = {}
        for sample in ["tumor", "normal"]:
            r1 = input_files[f"{sample}_r1"]
            r2 = input_files[f"{sample}_r2"]
            print(f"\n🚀 Aligning {sample}...")
            bam_path = genomicist.align_fastqs_with_llm_qc(r1, r2, sample, self)
            if not bam_path:
                raise RuntimeError(f"❌ Alignment failed or flagged for {sample}")
            bam_paths[sample] = bam_path
            print(f"[{sample}] ✅ Alignment complete.")

        print("🔧 Fixing read groups...")
        tumor_bam = genomicist.fix_read_groups(bam_paths["tumor"], "tumor")
        normal_bam = genomicist.fix_read_groups(bam_paths["normal"], "normal")

        print("🧬 Running variant calling...")
        filtered_vcf = genomicist.run_mutation_calling(tumor_bam, normal_bam, input_files["intervals_bed"], self)

        print("🧹 Filtering and summarizing high-confidence mutations...")
        self.select_high_confidence_mutations(filtered_vcf, "high_confidence_mutation.vcf")
        summary = self.summarize_mutations("high_confidence_mutation.vcf")
        print("✅ Final summary:\n", summary)


# ===============================
# Main Runner
# ===============================
if __name__ == "__main__":
    input_files = {
        "tumor_r1": "/data1/tlc/Zixin/data/TESLA_1_1.fastq.gz",
        "tumor_r2": "/data1/tlc/Zixin/data/TESLA_1_2.fastq.gz",
        "normal_r1": "/data1/tlc/Zixin/data/TESLA_2_1.fastq.gz",
        "normal_r2": "/data1/tlc/Zixin/data/TESLA_2_2.fastq.gz",
        "intervals_bed": "/data1/tlc/Zixin/bed/EXOME_REGIONS_PATIENTS_1_2_3_10_12_16_GRCh38.final.bed"
    }

    output_dir = "/data1/tlc/Zixin/pipeline_output2/DNA_Alignment"

    assert os.getenv("AZURE_OPENAI_API_KEY"), "❌ Please set AZURE_OPENAI_API_KEY in your environment."
    assert os.getenv("AZURE_OPENAI_ENDPOINT"), "❌ Please set AZURE_OPENAI_ENDPOINT in your environment."
    assert os.getenv("AZURE_OPENAI_API_VERSION"), "❌ Please set AZURE_OPENAI_API_VERSION in your environment."
    api_key = os.environ["AZURE_OPENAI_API_KEY"]

    genomicist = GenomicistAgent(reference_fasta="GCA_000001405.15_GRCh38_no_alt_analysis_set.fna", api_key=api_key, output_dir=output_dir)
    pi = PIAgent(api_key=api_key)

    pi.run_pipeline(input_files, genomicist)




# export HOME=/data1/tlc
# conda activate ragent
# export AZURE_OPENAI_ENDPOINT="https://azure-api-zixin.openai.azure.com/"
# export AZURE_OPENAI_API_VERSION="2024-12-01-preview"
# nohup python /data1/tlc/Zixin/mRNAVaccinationAgent_DNAAlignment_LLM.py > ./pipeline_output2/DNA_Alignment/run.log 2>&1 &
# tail -f /data1/tlc/Zixin/pipeline_output2/DNA_Alignment/run.log
