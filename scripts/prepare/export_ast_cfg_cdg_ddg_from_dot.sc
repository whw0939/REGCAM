import java.io.{File, PrintWriter}
import scala.io.Source
import scala.util.Using
import java.nio.file.{Files, Paths}
import java.nio.charset.StandardCharsets
import java.nio.file.StandardOpenOption.{APPEND, CREATE}
import scala.util.matching.Regex

/**
 * Export Joern AST nodes and AST/CFG/CDG/DDG edges for C source files.
 *
 * This script is intended to be run inside the Joern shell. It mirrors the input
 * directory structure under the output directory and writes one JSON file per C
 * file. The exported JSON schema matches the REGCAM preprocessing pipeline:
 *
 *   {
 *     "ast_nodes": [...],
 *     "ast_edges": [[src, dst], ...],
 *     "cfg_edges": [[src, dst], ...],
 *     "cdg_edges": [[src, dst], ...],
 *     "ddg_edges": [[src, dst], ...]
 *   }
 *
 * Usage examples:
 *   joern --script export_ast_cfg_cdg_ddg_from_dot.sc --params srcBaseArg=data/raw_c,outBaseArg=data/joern_json
 *   SRC_BASE=data/raw_c OUT_BASE=data/joern_json joern --script export_ast_cfg_cdg_ddg_from_dot.sc
 */

def prettyPrintJson(jsonStr: String): String = {
  val sb = new StringBuilder
  var indent = 0
  var inString = false
  var escape = false

  jsonStr.foreach { c =>
    if (escape) {
      sb.append(c)
      escape = false
    } else c match {
      case '\\' =>
        sb.append(c)
        escape = true
      case '"' =>
        sb.append(c)
        inString = !inString
      case '{' | '[' =>
        sb.append(c)
        if (!inString) {
          sb.append("\n")
          indent += 2
          sb.append(" " * indent)
        }
      case '}' | ']' =>
        if (!inString) {
          sb.append("\n")
          indent -= 2
          sb.append(" " * indent)
        }
        sb.append(c)
      case ',' =>
        sb.append(c)
        if (!inString) {
          sb.append("\n")
          sb.append(" " * indent)
        }
      case ':' =>
        sb.append(c)
        if (!inString) sb.append(" ")
      case other =>
        sb.append(other)
    }
  }
  sb.toString
}

def writeError(outputDir: String, filePath: String, errMessage: String): Unit = {
  val errPath = Paths.get(outputDir, "log", "graph_export.log")
  try {
    Files.createDirectories(errPath.getParent)
    val line = s"$filePath\n    $errMessage\n"
    Files.write(errPath, line.getBytes(StandardCharsets.UTF_8), CREATE, APPEND)
  } catch {
    case _: Throwable => ()
  }
}

def listCFiles(dir: File): Seq[File] =
  Option(dir.listFiles).toSeq.flatten
    .filter(f => f.isFile && f.getName.toLowerCase.endsWith(".c"))
    .sortBy(_.getAbsolutePath)

def listImmediateSubdirs(dir: File): Seq[File] =
  Option(dir.listFiles).toSeq.flatten
    .filter(_.isDirectory)
    .sortBy(_.getName)

val EdgeRe: Regex = "\"(\\d+)\"\\s*->\\s*\"(\\d+)\"".r

def parseDotEdges(dotText: String): List[(Long, Long)] =
  EdgeRe.findAllMatchIn(dotText)
    .map(m => (m.group(1).toLong, m.group(2).toLong))
    .toList

/**
 * Select a DOT file by index when Joern exports multiple graphs of one kind.
 */
def pickDotFile(outDir: File, kind: String, defaultIndex: Int): Option[File] = {
  val files = Option(outDir.listFiles).toSeq.flatten
    .filter(f => f.isFile && f.getName.matches(s"\\d+-$kind\\.dot"))
    .sortBy(f => f.getName.split("-")(0).toInt)

  if (files.isEmpty) None
  else if (defaultIndex < files.length) Some(files(defaultIndex))
  else Some(files.last)
}

def cleanTemporaryDotOutput(): File = {
  val outDir = new File("out")
  if (outDir.exists()) {
    Option(outDir.listFiles).toSeq.flatten.foreach { f =>
      if (f.isDirectory) {
        Option(f.listFiles).toSeq.flatten.foreach(_.delete())
        f.delete()
      } else {
        f.delete()
      }
    }
  } else {
    outDir.mkdirs()
  }
  outDir
}

def exportOne(filePath: String, outputDir: String): Unit = {
  val srcString = Using.resource(Source.fromFile(filePath, "UTF-8")) { src =>
    src.getLines().mkString("\n")
  }

  val dotOutDir = cleanTemporaryDotOutput()

  importCode.c.fromString(srcString)
  run.ossdataflow
  run.dumpast
  run.dumpcfg
  run.dumpcdg
  run.dumpddg

  val methods = cpg.method.l
  if (methods.isEmpty) {
    throw new RuntimeException("No method parsed for: " + filePath)
  }

  val method = methods(0)
  val astJson = method.ast.toJson

  def readDot(kind: String, index: Int): List[(Long, Long)] = {
    pickDotFile(dotOutDir, kind, index) match {
      case None => Nil
      case Some(f) =>
        val text = Using.resource(Source.fromFile(f, "UTF-8"))(_.mkString)
        parseDotEdges(text)
    }
  }

  val astEdges = readDot("ast", 0)
  val cfgEdges = readDot("cfg", 1)
  val cdgEdges = readDot("cdg", 1)
  val ddgEdges = readDot("ddg", 1)

  def toJsonPairs(edges: List[(Long, Long)]): String =
    edges.map { case (src, dst) => s"[$src,$dst]" }.mkString(",")

  val json =
    s"""{
       |  "ast_nodes": $astJson,
       |  "ast_edges": [${toJsonPairs(astEdges)}],
       |  "cfg_edges": [${toJsonPairs(cfgEdges)}],
       |  "cdg_edges": [${toJsonPairs(cdgEdges)}],
       |  "ddg_edges": [${toJsonPairs(ddgEdges)}]
       |}""".stripMargin

  val sourceName = new File(filePath).getName
  val outName =
    if (sourceName.toLowerCase.endsWith(".c")) sourceName.dropRight(2) + ".json"
    else sourceName + ".json"

  val outFile = new File(outputDir, outName)
  outFile.getParentFile.mkdirs()
  val writer = new PrintWriter(outFile)
  try {
    writer.write(prettyPrintJson(json))
  } finally {
    writer.close()
  }

  try { cpg.close() } catch { case _: Throwable => () }
  try { workspace.reset } catch { case _: Throwable => () }
}

def exportWrapper(filePath: String, outputDir: String): Unit = {
  val sourceName = new File(filePath).getName
  val outName =
    if (sourceName.toLowerCase.endsWith(".c")) sourceName.dropRight(2) + ".json"
    else sourceName + ".json"
  val outFile = new File(outputDir, outName)

  if (outFile.exists() && outFile.length() > 0) {
    println(s"[skip] $filePath -> ${outFile.getAbsolutePath}")
  } else {
    try {
      exportOne(filePath, outputDir)
    } catch {
      case e: Throwable =>
        writeError(outputDir, filePath, "joern error:\n        " + e.toString)
    }
  }
}

def processBase(srcBase: String, outBase: String): Unit = {
  val srcRoot = new File(srcBase)
  val outRoot = new File(outBase)

  if (!srcRoot.exists() || !srcRoot.isDirectory) {
    throw new IllegalArgumentException("Source directory does not exist: " + srcBase)
  }

  outRoot.mkdirs()

  val rootCFiles = listCFiles(srcRoot)
  println(s"[processBase] src=$srcBase out=$outBase rootCFiles=${rootCFiles.size}")
  rootCFiles.foreach { f =>
    exportWrapper(f.getAbsolutePath, outRoot.getAbsolutePath)
  }

  val subdirs = listImmediateSubdirs(srcRoot)
  println(s"[processBase] subdirs=${subdirs.map(_.getName).mkString(",")}")

  subdirs.foreach { subdir =>
    val outDir = new File(outRoot, subdir.getName)
    outDir.mkdirs()
    val cFiles = listCFiles(subdir)
    println(s"  - ${subdir.getName}: ${cFiles.size} .c files")
    cFiles.foreach { f =>
      exportWrapper(f.getAbsolutePath, outDir.getAbsolutePath)
    }
  }
}

@main def export_ast_cfg_cdg_ddg_from_dot(
  srcBaseArg: String = "",
  outBaseArg: String = ""
): Unit = {
  val defaultSrc = "data/raw_c"
  val defaultOut = "data/joern_json"

  val srcBase = Option(srcBaseArg).filter(_.nonEmpty)
    .orElse(sys.env.get("SRC_BASE"))
    .getOrElse(defaultSrc)

  val outBase = Option(outBaseArg).filter(_.nonEmpty)
    .orElse(sys.env.get("OUT_BASE"))
    .getOrElse(defaultOut)

  processBase(srcBase, outBase)
  println(s"[done] Exported Joern JSON files under: $outBase")
}
