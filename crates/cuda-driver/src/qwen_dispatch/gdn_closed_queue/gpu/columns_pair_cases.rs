//! GPU test cases of the GDN row queue: queued results must match the scalar sequence bit for bit, including retained
//! batched QKV rows (non-finite words in other rows are ignored, in the used row they refuse at the first stage).

use super::{
    CHANNELS, Context, DeviceBuffer, Error, GdnQueueStage, GdnRowCompletion, GdnRowQueue, Poison, Report, Result, Row,
    bytes, column_image, combine, queued, queued_columns, scalar, upload,
};

/// The batched image of one retained-row case: the salt, the number of rows and the used row.
#[derive(Clone, Copy)]
pub(super) struct ColumnsCase {
    pub(super) salt: usize,
    pub(super) tokens: usize,
    pub(super) used: usize,
}

/// Which rows of the batched image carry a non-finite word.
#[derive(Clone, Copy)]
pub(super) struct ColumnsPoison {
    pub(super) used: bool,
    pub(super) other: bool,
}

/// Retained-row QKV must match the original sequence over the same row bit for
/// bit; non-finite words in OTHER rows must not matter, in the used row they
/// must refuse at the first stage.
pub(super) fn columns_pair(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    case: ColumnsCase,
    poison: ColumnsPoison,
    report: &mut Report,
) -> Result<()> {
    let ColumnsCase { salt, tokens, used } = case;
    let ColumnsPoison { used: poison_used, other: poison_other } = poison;
    let image = poisoned_image(salt, tokens, used, poison_used, poison_other);
    let mut old = Row::new(context, salt, Poison::default())?;
    let actual = Row::new(context, salt, Poison::default())?;
    let columns = upload(context, &image)?;
    let retained = RetainedColumns { buffer: &columns, row: used, poisoned: poison_used };
    let operation = compare_columns(context, queue, (&mut old, &actual), retained, report);
    combine(combine(combine(operation, old.release()), actual.release()), columns.release())
}

/// The batched host image with a non-finite word in the used row and/or in another row.
fn poisoned_image(salt: usize, tokens: usize, used: usize, poison_used: bool, poison_other: bool) -> Vec<f32> {
    let nan = f32::from_bits(0x7fc0_0001);
    let mut image = column_image(salt, tokens, used);
    if poison_used {
        image[used * CHANNELS + 17] = nan;
    }
    if poison_other {
        let other = (used + 1) % tokens;
        image[other * CHANNELS + 3] = nan;
    }
    image
}

/// The retained batched QKV owner, the used row index and whether that row is poisoned.
#[derive(Clone, Copy)]
struct RetainedColumns<'a> {
    buffer: &'a DeviceBuffer<'a>,
    row: usize,
    poisoned: bool,
}

/// The original sequence over `rows.0`, then the queued program over `rows.1` with the retained `columns`.
fn compare_columns(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    rows: (&mut Row<'_>, &Row<'_>),
    columns: RetainedColumns<'_>,
    report: &mut Report,
) -> Result<()> {
    let (old, actual) = rows;
    let RetainedColumns { buffer, row, poisoned: poison_used } = columns;
    scalar(context, old)?;
    let expected = old.products()?;
    let completion = queued_columns(queue, actual, buffer, row)?;
    report.guards += 1;
    if poison_used {
        note_qkv_refusal(&completion, report);
        return Ok(());
    }
    let history =
        completion.into_next_history().map_err(|_| Error::InvalidDriverValue("unexpected GDN column refusal"))?;
    let found = actual.products()?;
    compare(&expected, &found, report);
    if bytes(&history) != found[0] {
        report.differences += 1;
    }
    report.rows += 1;
    Ok(())
}

/// A poisoned used row must refuse at the first stage (the QKV scan).
fn note_qkv_refusal(completion: &GdnRowCompletion, report: &mut Report) {
    if completion.numerical_refusal() == Some(GdnQueueStage::Qkv) {
        report.refusals += 1;
    } else {
        report.differences += 1;
    }
}

pub(super) fn compare(old: &[Vec<u8>], actual: &[Vec<u8>], report: &mut Report) {
    assert_eq!(old.len(), actual.len());
    for (a, b) in old.iter().zip(actual) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            report.words += 1;
            report.differences += usize::from(x != y);
        }
    }
}

/// A clean row on the SAME queue must match the original sequence bit for bit.
pub(super) fn clean_pair(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    salt: usize,
    report: &mut Report,
) -> Result<()> {
    let mut old = Row::new(context, salt, Poison::default())?;
    let actual = Row::new(context, salt, Poison::default())?;
    let operation = (|| {
        scalar(context, &mut old)?;
        let expected = old.products()?;
        let completion = queued(queue, &actual)?;
        if completion.numerical_refusal().is_some() {
            return Err(Error::InvalidDriverValue("unexpected GDN row refusal"));
        }
        let history =
            completion.into_next_history().map_err(|_| Error::InvalidDriverValue("missing GDN next history"))?;
        let found = actual.products()?;
        compare(&expected, &found, report);
        // The fetched canonical history is exactly the next-history owner.
        if bytes(&history) != found[0] {
            report.differences += 1;
        }
        report.rows += 1;
        Ok(())
    })();
    combine(combine(operation, old.release()), actual.release())
}

pub(super) fn refusal_case(
    context: &Context<'_>,
    queue: &mut GdnRowQueue<'_>,
    poison: Poison,
    expected: GdnQueueStage,
    report: &mut Report,
) -> Result<()> {
    let row = Row::new(context, 5, poison)?;
    let operation = (|| {
        let completion = queued(queue, &row)?;
        report.guards += 1;
        if completion.numerical_refusal() != Some(expected) || completion.into_next_history().err() != Some(expected) {
            report.differences += 1;
        } else {
            report.refusals += 1;
        }
        Ok(())
    })();
    combine(operation, row.release())
}

pub(super) fn refuse<T>(result: Result<T>, expected: Error, report: &mut Report) -> Result<()> {
    report.guards += 1;
    match result {
        Err(error) if error == expected => {
            report.refusals += 1;
            Ok(())
        }
        Ok(_) => {
            report.differences += 1;
            Ok(())
        }
        Err(error) => Err(error),
    }
}
