//! Tables of facts: rows the game gives, rows generated from a parent's, and stages reading the
//! row a runtime is focused on.
//!
//! The pack below has a generated hierarchy (sectors, each with systems that share its mass) and
//! a given table of villages with houses generated under each, and two stages: one reads the
//! focused system's column, the other reads nothing but noise.

use std::collections::BTreeMap;
use std::sync::Arc;
use wave_forge::stages::{
    AUTHORED, Facts, GivenRow, Pack, PackError, RowId, Runtime, StageError, Table, Value,
};
use wave_forge::{ChunkCoord, FocusPoint};

const PACK: &str = r#"(
    version: 1,
    tables: [
        (name: "sectors", kind: Generated(count: Constant(24.0), columns: [
            ("mass", Floor(Random(0.0, 100000.0))),
        ])),
        (name: "systems", kind: Generated(parent: Some("sectors"), count: Floor(Random(1.0, 12.0)),
            columns: [
                ("mass", Share("mass")),
                ("order", Index),
                ("of", Count),
                ("radius", Random(4.0, 40.0)),
            ])),
        (name: "villages", kind: Given(columns: [
            ("population", Number),
            ("culture", Names(["river", "hill"])),
        ])),
        (name: "houses", kind: Generated(parent: Some("villages"),
            count: Floor(Mul(Parent("population"), Constant(0.1))),
            columns: [("floors", Floor(Random(1.0, 4.0)))])),
    ],
    stages: [
        (name: "terrain", kind: Field(Mul(Row("systems", "radius"), Noise(frequency: 0.1, octaves: 2)))),
        (name: "hills", kind: Field(Noise(frequency: 0.05, octaves: 3))),
        (name: "wealth", kind: Field(Add(Input("hills"), Row("villages", "population")))),
    ],
)"#;

fn pack() -> Arc<Pack> {
    Arc::new(Pack::parse(PACK).expect("a valid pack"))
}

fn village(id: u64, population: f32, culture: &str) -> GivenRow {
    GivenRow {
        id,
        values: BTreeMap::from([
            ("population".to_owned(), Value::Number(population)),
            ("culture".to_owned(), Value::Name(culture.to_owned())),
        ]),
    }
}

fn table<'f>(facts: &'f Facts, name: &str) -> &'f Table {
    facts.table(name).expect("a table")
}

#[test]
fn a_share_of_a_parent_budget_adds_up_to_it_exactly() {
    let facts = Facts::new(pack(), 11).expect("facts");
    let (sectors, systems) = (table(&facts, "sectors"), table(&facts, "systems"));

    let mass = systems.column("mass").expect("a column");
    for sector in &sectors.rows {
        let parts: Vec<f32> = systems
            .rows
            .iter()
            .filter(|row| row.id.0[..1] == sector.id.0[..])
            .map(|row| row.values[mass])
            .collect();
        assert!(!parts.is_empty());
        assert!(parts.iter().all(|part| part.fract() == 0.0 && *part >= 0.0));
        assert_eq!(
            parts.iter().sum::<f32>(),
            sector.values[0],
            "{:?}",
            sector.id
        );
    }
}

#[test]
fn a_generated_row_is_its_parents_id_and_its_place_among_its_siblings() {
    let facts = Facts::new(pack(), 11).expect("facts");
    let systems = table(&facts, "systems");
    let (order, of) = (
        systems.column("order").expect("a column"),
        systems.column("of").expect("a column"),
    );

    for row in &systems.rows {
        let siblings = systems
            .rows
            .iter()
            .filter(|other| other.id.0[0] == row.id.0[0])
            .count();
        assert_eq!(row.id.0.len(), 2);
        assert_eq!(row.id.0[1] as f32, row.values[order]);
        assert_eq!(siblings as f32, row.values[of]);
    }
}

#[test]
fn the_same_seed_gives_the_same_tables_and_another_seed_others() {
    let first = Facts::new(pack(), 11).expect("facts");
    let again = Facts::new(pack(), 11).expect("facts");
    let other = Facts::new(pack(), 12).expect("facts");

    assert_eq!(table(&first, "systems"), table(&again, "systems"));
    assert_ne!(table(&first, "systems"), table(&other, "systems"));
}

#[test]
fn adding_a_given_row_never_changes_another_rows_children() {
    let mut facts = Facts::new(pack(), 3).expect("facts");
    facts
        .give(
            "villages",
            vec![village(40, 30.0, "river"), village(7, 55.0, "hill")],
        )
        .expect("villages");
    let before = table(&facts, "houses").clone();

    facts
        .give(
            "villages",
            vec![
                village(40, 30.0, "river"),
                village(7, 55.0, "hill"),
                village(12, 90.0, "hill"),
            ],
        )
        .expect("villages");

    let after = table(&facts, "houses");
    let kept: Vec<_> = after
        .rows
        .iter()
        .filter(|row| row.id.0[0] != 12)
        .cloned()
        .collect();
    assert_eq!(kept, before.rows);
    assert_eq!(after.rows.len(), before.rows.len() + 9);
}

#[test]
fn a_given_row_is_checked_against_its_columns_and_nothing_changes_on_an_error() {
    let mut facts = Facts::new(pack(), 3).expect("facts");
    facts
        .give("villages", vec![village(1, 10.0, "river")])
        .expect("villages");
    let mut missing = village(2, 10.0, "hill");
    missing.values.remove("culture");

    let refusals = [
        facts
            .clone()
            .give("villages", vec![village(2, 10.0, "sea")]),
        facts.clone().give("villages", vec![missing]),
        facts.clone().give(
            "villages",
            vec![village(2, 1.0, "hill"), village(2, 3.0, "river")],
        ),
        facts
            .clone()
            .give("villages", vec![village(2, f32::NAN, "hill")]),
        facts.clone().give("systems", Vec::new()),
    ];
    let unknown = facts.give("towns", Vec::new());
    // A refusal of the facts themselves, its first row good and its second a duplicate, leaves
    // the table as it was, not half given.
    let before = table(&facts, "villages").clone();
    let in_place = facts.give(
        "villages",
        vec![village(2, 1.0, "hill"), village(2, 3.0, "river")],
    );

    assert!(
        matches!(&in_place, Err(StageError::Table { table, .. }) if table == "villages"),
        "{in_place:?}"
    );
    assert_eq!(table(&facts, "villages"), &before);
    for refusal in refusals {
        assert!(
            matches!(&refusal, Err(StageError::Table { table, .. }) if table == "villages" || table == "systems"),
            "{refusal:?}"
        );
    }
    assert_eq!(unknown, Err(StageError::UnknownTable("towns".to_owned())));
    assert_eq!(table(&facts, "villages").rows.len(), 1);
}

#[test]
fn a_number_that_is_not_finite_is_refused_as_such() {
    let mut facts = Facts::new(pack(), 3).expect("facts");

    let refusal = facts.give("villages", vec![village(2, f32::INFINITY, "hill")]);

    assert!(
        matches!(&refusal, Err(StageError::Table { message, .. }) if message.contains("not a finite number")),
        "{refusal:?}"
    );
}

/// Every value of `stage` in the chunks around the origin.
fn generated(runtime: &mut Runtime, stage: &str) -> Vec<f32> {
    runtime
        .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 1)], &[stage])
        .expect("a stage");
    runtime.run_until_idle().expect("the stages run");
    (-1..=1)
        .flat_map(|y| (-1..=1).map(move |x| ChunkCoord::new(x, y, 0)))
        .flat_map(|chunk| {
            runtime
                .field(stage, chunk)
                .expect("generated")
                .values
                .clone()
        })
        .collect()
}

#[test]
fn a_stage_reads_the_focused_rows_column_and_a_new_focus_regenerates_it() {
    let pack = pack();
    let facts = Facts::new(Arc::clone(&pack), 5).expect("facts");
    let first = RowId(vec![0, 0]);
    let second = RowId(vec![3, 0]);
    let fresh = |row: &RowId| {
        let mut runtime = Runtime::new(Arc::clone(&pack), 5, [8, 8]);
        runtime.set_facts(facts.clone()).expect("facts");
        runtime.focus("systems", row.clone()).expect("a row");
        generated(&mut runtime, "terrain")
    };
    let mut runtime = Runtime::new(Arc::clone(&pack), 5, [8, 8]);
    runtime.set_facts(facts.clone()).expect("facts");
    runtime.focus("systems", first.clone()).expect("a row");
    let on_first = generated(&mut runtime, "terrain");

    let dropped = runtime.focus("systems", second.clone()).expect("a row");
    let on_second = generated(&mut runtime, "terrain");

    assert_eq!(dropped.len(), 9);
    assert_eq!(on_first, fresh(&first));
    assert_eq!(on_second, fresh(&second));
    assert_ne!(on_first, on_second);
}

#[test]
fn new_facts_drop_only_the_stages_that_read_a_changed_table() {
    let pack = pack();
    let mut facts = Facts::new(Arc::clone(&pack), 5).expect("facts");
    facts
        .give("villages", vec![village(1, 20.0, "river")])
        .expect("villages");
    let mut runtime = Runtime::new(Arc::clone(&pack), 5, [8, 8]);
    runtime.set_facts(facts.clone()).expect("facts");
    runtime.focus("villages", RowId(vec![1])).expect("a row");
    let before = generated(&mut runtime, "wealth");

    facts
        .give("villages", vec![village(1, 70.0, "river")])
        .expect("villages");
    let dropped = runtime.set_facts(facts).expect("facts");
    let after = generated(&mut runtime, "wealth");

    assert!(
        dropped.iter().all(|(stage, _)| stage == "wealth"),
        "{dropped:?}"
    );
    assert_eq!(dropped.len(), 9);
    for (low, high) in before.iter().zip(&after) {
        assert!((high - low - 50.0).abs() < 1e-3, "{low} then {high}");
    }
}

#[test]
fn a_stage_reading_a_row_without_a_focus_names_the_table() {
    let pack = pack();
    let mut runtime = Runtime::new(Arc::clone(&pack), 5, [8, 8]);
    runtime
        .set_facts(Facts::new(Arc::clone(&pack), 5).expect("facts"))
        .expect("facts");
    runtime
        .request(
            &[FocusPoint::new(ChunkCoord::new(0, 0, 0), 0)],
            &["terrain"],
        )
        .expect("a stage");

    let result = runtime.run_until_idle();

    assert_eq!(result, Err(StageError::NoFocus("systems".to_owned())));
}

#[test]
fn facts_of_another_seed_or_a_row_that_is_not_there_are_refused() {
    let pack = pack();
    let mut runtime = Runtime::new(Arc::clone(&pack), 5, [8, 8]);

    let before = runtime.focus("systems", RowId(vec![0, 0]));
    let other = runtime.set_facts(Facts::new(Arc::clone(&pack), 6).expect("facts"));
    runtime
        .set_facts(Facts::new(Arc::clone(&pack), 5).expect("facts"))
        .expect("facts");
    let missing = runtime.focus("systems", RowId(vec![0, 999]));

    assert_eq!(before, Err(StageError::NoFacts));
    assert_eq!(other, Err(StageError::OtherFacts));
    assert!(
        matches!(missing, Err(StageError::Table { .. })),
        "{missing:?}"
    );
}

fn refusal(tables: &str, stages: &str) -> PackError {
    Pack::parse(&format!(
        "(version: 1, tables: [{tables}], stages: [{stages}])"
    ))
    .expect_err("a refused pack")
}

#[test]
fn an_expression_reading_what_its_place_cannot_is_refused_by_name() {
    let root = r#"(name: "stars", kind: Generated(count: Constant(3.0), columns: [("mass", Constant(10.0))]))"#;

    let cases = [
        (
            refusal(root, r#"(name: "a", kind: Field(Random(0.0, 1.0)))"#),
            "a",
        ),
        (
            refusal(root, r#"(name: "a", kind: Field(Row("stars", "age")))"#),
            "a",
        ),
        (
            refusal(
                r#"(name: "t", kind: Generated(count: Constant(1.0), columns: [("x", Noise(frequency: 0.1, octaves: 1))]))"#,
                "",
            ),
            "t",
        ),
        (
            refusal(
                &format!(
                    r#"{root}, (name: "t", kind: Generated(parent: Some("stars"), count: Share("mass"), columns: []))"#
                ),
                "",
            ),
            "t",
        ),
        (
            refusal(
                r#"(name: "t", kind: Generated(count: Constant(1.0), columns: [("x", Parent("mass"))]))"#,
                "",
            ),
            "t",
        ),
    ];

    for (error, name) in cases {
        let named = match &error {
            PackError::Invalid { stage, .. } => stage,
            PackError::InvalidTable { table, .. } => table,
            other => panic!("{other:?}"),
        };
        assert_eq!(named, name, "{error}");
    }
}

#[test]
fn tables_whose_parents_lead_back_to_them_are_refused() {
    let error = refusal(
        r#"(name: "a", kind: Generated(parent: Some("b"), count: Constant(1.0), columns: [])),
           (name: "b", kind: Generated(parent: Some("a"), count: Constant(1.0), columns: []))"#,
        "",
    );

    assert!(matches!(error, PackError::InvalidTable { .. }), "{error}");
}

#[test]
fn new_facts_that_leave_the_focused_row_as_it_was_drop_nothing_that_reads_it() {
    let pack = pack();
    let mut facts = Facts::new(Arc::clone(&pack), 5).expect("facts");
    facts
        .give("villages", vec![village(1, 20.0, "river")])
        .expect("villages");
    let mut runtime = Runtime::new(Arc::clone(&pack), 5, [8, 8]);
    runtime.set_facts(facts.clone()).expect("facts");
    runtime.focus("villages", RowId(vec![1])).expect("a row");
    generated(&mut runtime, "wealth");

    facts
        .give(
            "villages",
            vec![village(1, 20.0, "river"), village(2, 70.0, "hill")],
        )
        .expect("villages");
    let dropped = runtime.set_facts(facts).expect("facts");

    assert_eq!(dropped, Vec::new());
}

/// The pack with two authored systems in sector 3 and one in sector 7, and bodies generated under
/// every system, authored ones too.
fn authored_pack() -> Arc<Pack> {
    let text = PACK
        .replace(
            r#"                ("radius", Random(4.0, 40.0)),
            ])),"#,
            r#"                ("radius", Random(4.0, 40.0)),
            ],
            authored: [
                (parent: [3], id: 0, values: [("mass", 1.0), ("order", 0.0), ("of", 0.0), ("radius", 1.0)]),
                (parent: [3], id: 7, values: [("mass", 2.0), ("order", 0.0), ("of", 0.0), ("radius", 2.5)]),
                (parent: [7], id: 0, values: [("mass", 3.0), ("order", 0.0), ("of", 0.0), ("radius", 9.0)]),
            ])),
        (name: "bodies", kind: Generated(parent: Some("systems"), count: Constant(2.0),
            columns: [("size", Mul(Parent("radius"), Random(0.5, 1.5)))])),"#,
        );
    Arc::new(Pack::parse(&text).expect("a valid pack"))
}

#[test]
fn authored_rows_take_their_place_without_moving_a_generated_row() {
    let plain = Facts::new(pack(), 11).expect("facts");
    let authored = Facts::new(authored_pack(), 11).expect("facts");

    let (before, after) = (table(&plain, "systems"), table(&authored, "systems"));
    let generated: Vec<_> = after
        .rows
        .iter()
        .filter(|row| row.id.0[1] < AUTHORED)
        .cloned()
        .collect();
    assert_eq!(generated, before.rows, "every generated system as it was");
    let added: Vec<(Vec<u64>, f32)> = after
        .rows
        .iter()
        .filter(|row| row.id.0[1] >= AUTHORED)
        .map(|row| (row.id.0.clone(), row.values[3]))
        .collect();
    assert_eq!(
        added,
        vec![
            (vec![3, AUTHORED], 1.0),
            (vec![3, AUTHORED + 7], 2.5),
            (vec![7, AUTHORED], 9.0),
        ]
    );
    assert!(
        after.rows.windows(2).all(|pair| pair[0].id < pair[1].id),
        "rows in the order of their ids"
    );
}

#[test]
fn an_authored_row_has_children_generated_as_any_row_does() {
    let facts = Facts::new(authored_pack(), 11).expect("facts");

    let bodies = table(&facts, "bodies");
    let sol: Vec<&RowId> = bodies
        .rows
        .iter()
        .map(|row| &row.id)
        .filter(|id| id.0[..2] == [3, AUTHORED + 7])
        .collect();

    assert_eq!(
        sol,
        vec![
            &RowId(vec![3, AUTHORED + 7, 0]),
            &RowId(vec![3, AUTHORED + 7, 1])
        ]
    );
}

#[test]
fn an_authored_row_is_checked_against_its_table() {
    let with = |authored: &str| {
        PACK.replace(
            r#"                ("radius", Random(4.0, 40.0)),
            ])),"#,
            &format!(
                r#"                ("radius", Random(4.0, 40.0)),
            ], authored: [{authored}])),"#
            ),
        )
    };
    let missing = with(r#"(parent: [3], id: 0, values: [("mass", 1.0)])"#);
    let unknown = with(
        r#"(parent: [3], id: 0, values: [("mass", 1.0), ("order", 0.0), ("of", 0.0), ("radius", 1.0), ("age", 2.0)])"#,
    );
    let twice = with(
        r#"(parent: [3], id: 0, values: [("mass", 1.0), ("order", 0.0), ("of", 0.0), ("radius", 1.0)]),
           (parent: [3], id: 0, values: [("mass", 1.0), ("order", 0.0), ("of", 0.0), ("radius", 1.0)])"#,
    );
    let orphan = with(
        r#"(parent: [99], id: 0, values: [("mass", 1.0), ("order", 0.0), ("of", 0.0), ("radius", 1.0)])"#,
    );

    for (text, what) in [
        (missing, "a missing column"),
        (unknown, "an unknown column"),
        (twice, "one id twice"),
    ] {
        assert!(
            matches!(Pack::parse(&text), Err(PackError::InvalidTable { .. })),
            "{what}: {:?}",
            Pack::parse(&text)
        );
    }
    let pack = Arc::new(Pack::parse(&orphan).expect("its parent is known only once generated"));
    assert!(matches!(
        Facts::new(pack, 11),
        Err(StageError::Table { .. })
    ));
}

/// The best of three timings of a field that reads one column of a focused given row 16 times a
/// column, over 49 chunks, with the table `columns` wide and the column read its last.
fn time_reading_the_last_column(columns: usize) -> std::time::Duration {
    let names = (0..columns)
        .map(|at| format!(r#"("column{at}", Number)"#))
        .collect::<Vec<_>>()
        .join(",");
    let read = format!(r#"Row("wide", "column{}")"#, columns - 1);
    let sum = (0..16).fold("Constant(0.0)".to_owned(), |sum, _| {
        format!("Add({sum}, {read})")
    });
    let pack = Arc::new(
        Pack::parse(&format!(
            r#"(
                version: 1,
                tables: [(name: "wide", kind: Given(columns: [{names}]))],
                stages: [(name: "f", scale: 1, kind: Field({sum}))],
            )"#
        ))
        .expect("a valid pack"),
    );
    let row = GivenRow {
        id: 1,
        values: (0..columns)
            .map(|at| (format!("column{at}"), Value::Number(1.0)))
            .collect(),
    };
    let mut facts = Facts::new(Arc::clone(&pack), 1).expect("facts");
    facts.give("wide", vec![row]).expect("a valid row");
    (0..3)
        .map(|_| {
            let mut runtime = Runtime::new(Arc::clone(&pack), 1, [16, 16]);
            runtime.set_facts(facts.clone()).expect("facts");
            runtime.focus("wide", RowId(vec![1])).expect("a row");
            let started = std::time::Instant::now();
            runtime
                .request(&[FocusPoint::new(ChunkCoord::new(0, 0, 0), 3)], &["f"])
                .expect("a request");
            runtime.run_until_idle().expect("no stage fails");
            started.elapsed()
        })
        .min()
        .expect("three timings")
}

#[test]
fn a_row_read_costs_the_same_however_wide_its_table_is() {
    let narrow = time_reading_the_last_column(1);

    let wide = time_reading_the_last_column(2000);

    // Finding the column by comparing names in turn made the wide table over 100 times slower;
    // the bound leaves room for a busy machine.
    assert!(
        wide < narrow * 10,
        "reading a column of 2000 took {wide:?}, of one {narrow:?}"
    );
}
