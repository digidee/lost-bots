use super::*;

#[derive(Clone, Debug)]
pub struct BenchRun {
    pub planet: u32,
    pub seed: u64,
    pub theme: &'static str,
    pub policy: &'static str,
    pub won: bool,
    pub saved: usize,
    pub quota: usize,
    pub lost: usize,
    pub skills: u32,
    pub ticks: u32,
    pub time_limit: u32,
}

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub results: Vec<BenchRun>,
    pub runs: u64,
    pub wins: u64,
    pub total_saved: usize,
    pub total_lost: usize,
    pub total_skills: u64,
    total_time_left_pct: u64,
}

impl BenchReport {
    pub fn survival_pct(&self) -> f64 {
        let bots = self.total_saved + self.total_lost;
        if bots == 0 {
            0.0
        } else {
            self.total_saved as f64 / bots as f64 * 100.0
        }
    }

    pub fn avg_time_left_pct(&self) -> f64 {
        if self.runs == 0 {
            0.0
        } else {
            self.total_time_left_pct as f64 / self.runs as f64
        }
    }

    pub fn avg_skills(&self) -> f32 {
        self.total_skills as f32 / self.runs.max(1) as f32
    }

    pub fn format_ascii(&self) -> String {
        use std::fmt::Write;

        let mut output = String::new();
        writeln!(output, "LOST BOTS OPTIMAL AI BENCHMARK").unwrap();
        writeln!(
            output,
            "PLANET  SEED  THEME      POLICY  WON  SAVED  QUOTA  LOST  SKILLS  TICKS  LIMIT"
        )
        .unwrap();
        writeln!(output, "------  ----  ---------  ------  ---  -----  -----  ----  ------  -----  -----").unwrap();
        for run in &self.results {
            writeln!(
                output,
                "{:6}  {:4}  {:9}  {:6}  {:3}  {:5}  {:5}  {:4}  {:6}  {:5}  {:5}",
                run.planet,
                run.seed,
                run.theme,
                run.policy,
                if run.won { "YES" } else { "NO" },
                run.saved,
                run.quota,
                run.lost,
                run.skills,
                run.ticks,
                run.time_limit
            )
            .unwrap();
        }
        let policies = [
            self.results.iter().filter(|run| run.policy == "FAST").count(),
            self.results.iter().filter(|run| run.policy == "SAFE").count(),
            self.results.iter().filter(|run| run.policy == "THRIFTY").count(),
            self.results.iter().filter(|run| run.policy == "MINIMAL").count(),
            self.results.iter().filter(|run| run.policy == "SURGICAL").count(),
            self.results.iter().filter(|run| run.policy == "PARSIMONY").count(),
        ];
        writeln!(
            output,
            "TOTAL  runs={} wins={} saved={} lost={} survival={:.2}% avg_time_left={:.2}% avg_skills={:.2}",
            self.runs,
            self.wins,
            self.total_saved,
            self.total_lost,
            self.survival_pct(),
            self.avg_time_left_pct(),
            self.avg_skills()
        )
        .unwrap();
        writeln!(
            output,
            "POLICIES FAST={} SAFE={} THRIFTY={} MINIMAL={} SURGICAL={} PARSIMONY={}",
            policies[0], policies[1], policies[2], policies[3], policies[4], policies[5]
        )
        .unwrap();
        output
    }
}

pub fn run_benchmark(max_planet: u32, seeds_per_planet: u64) -> BenchReport {
    let jobs: Vec<(u32, u64)> = (1..=max_planet)
        .flat_map(|planet| (0..seeds_per_planet).map(move |seed| (planet, seed)))
        .collect();
    let results = if jobs.len() <= 2 {
        jobs.into_iter()
            .map(|(planet, seed)| run_benchmark_job(planet, seed))
            .collect()
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let worker_count = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(jobs.len());
        let results = std::sync::Mutex::new(
            (0..jobs.len()).map(|_| None).collect::<Vec<Option<BenchRun>>>(),
        );
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                let next = &next;
                let results = &results;
                let jobs = &jobs;
                scope.spawn(move || loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(planet, seed)) = jobs.get(index) else {
                        break;
                    };
                    let run = run_benchmark_job(planet, seed);
                    results.lock().unwrap()[index] = Some(run);
                });
            }
        });
        results.into_inner().unwrap().into_iter().map(Option::unwrap).collect()
    };
    let mut report = BenchReport {
        results,
        runs: 0,
        wins: 0,
        total_saved: 0,
        total_lost: 0,
        total_skills: 0,
        total_time_left_pct: 0,
    };
    for run in &report.results {
        report.runs += 1;
        report.wins += u64::from(run.won);
        report.total_saved += run.saved;
        report.total_lost += run.lost;
        report.total_skills += u64::from(run.skills);
        report.total_time_left_pct += u64::from(
            run.time_limit.saturating_sub(run.ticks) * 100 / run.time_limit,
        );
    }
    report
}

pub fn run_benchmark_job(planet: u32, seed: u64) -> BenchRun {
    let level = crate::voxel::r#gen::generate_level(planet, seed);
    let theme = level.world.theme.name();
    let time_limit = level.time_limit_ticks;
    let quota = level.quota;
    let mut sim = GameSim::new(level);
    let mut solver = AutoSolver::new(&sim.level);
    while sim.status == crate::sim::GameStatus::Running && sim.tick < time_limit {
        solver.step(&mut sim);
        sim.tick();
    }
    let lost = sim
        .bots
        .iter()
        .filter(|bot| matches!(bot.state, BotState::Splatted | BotState::LostToHazard))
        .count();
    BenchRun {
        planet,
        seed,
        theme,
        policy: solver.policy_name,
        won: sim.status == crate::sim::GameStatus::Won,
        saved: sim.saved,
        quota,
        lost,
        skills: solver.skills_assigned,
        ticks: sim.tick,
        time_limit,
    }
}

